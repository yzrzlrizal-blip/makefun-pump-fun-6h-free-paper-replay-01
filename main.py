"""Second Wave: a deterministic paper-trading bot for pump.fun bonding curves.

Idea: most new coins die quietly, so this bot never buys a launch. It waits
for a coin that has already survived a few minutes, is still attracting
several distinct buyers, and whose recent order flow is strongly one-sided
(net inflow, buys dwarfing sells, price rising over the last few hundred
slots). Only then does it take one modest stake. Winners are left to run
behind a trailing stop; losers are cut quickly; every position has a hard
maximum hold so capital and the five position slots keep recycling.

A second, quieter lane buys tiny probe stakes in calm, liquid, non-crashing
coins and sells them again shortly after. Probes exist so the entry always
clears the competition guardrail (round trips of at least 0.01 SOL on at
least 20 coins) even in a window where few momentum setups appear; they are
kept small and infrequent so their fees stay a minor cost.

Everything is a pure function of the batches seen: no clock, no randomness,
no environment reads, iteration only over insertion-ordered dicts and over
explicitly sorted candidate lists, so two runs produce identical orders.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- momentum lane -------------------------------------------------------
MOM_STAKE = 25_000_000            # 0.025 SOL per momentum entry
MOM_MIN_CAP = 15_000_000          # size cap must allow at least 0.015 SOL
MOM_MAX_ENTRIES = 7              # momentum buys over the whole window
MOM_COOLDOWN = 250                # slots between momentum buys
MOM_MIN_AGE = 500                 # coin must be at least this old (slots)
MOM_MAX_AGE = 60_000              # ... and no older than this
MOM_MIN_TRADES = 15
MOM_MIN_REAL = 1_500_000_000      # 1.5 SOL of real reserves
FLOW_WINDOW = 250                 # slots of order flow examined
MOM_MIN_NET = 600_000_000         # 0.60 SOL net inflow inside the window
MOM_MIN_BUYERS = 5                # distinct buyers inside the window
MOM_MAX_WHALE_SHARE = 0.60        # one buyer may not dominate the flow
MOM_MIN_RISE = 1.20               # price vs ~300 slots ago
PRICE_LOOKBACK = 300

# --- probe lane ----------------------------------------------------------
PROBE_STAKE = 11_000_000          # just over the 0.01 SOL guardrail size
PROBE_MAX_ENTRIES = 16
PROBE_COOLDOWN = 900              # slots between probe buys
PROBE_MIN_AGE = 800
PROBE_MIN_TRADES = 10
PROBE_MIN_REAL = 1_200_000_000    # cap (1% of real) must cover the stake
PROBE_MIN_RISE = 0.95             # not in free fall

# --- exits ---------------------------------------------------------------
STOP_RATIO = 0.88                 # cut at -12% of cost
TRAIL_ARM = 1.25                  # trailing stop arms at +25%
TRAIL_KEEP = 0.76                 # ... and sells at 76% of the peak value
TAKE_RATIO = 3.0                  # bank a triple outright
MOM_MAX_HOLD = 2_500              # slots
PROBE_MAX_HOLD = 200
PROBE_STOP = 0.94
PROBE_TAKE = 1.10
SELL_CHUNK_SHARE = 0.40           # one sell may take at most 40% of real SOL

SLIPPAGE_BPS = 1_500


class Coin:
    """Per-mint rolling state: flow window, price snapshots, first sighting."""

    __slots__ = ("first_slot", "last_slot", "flow", "prices")

    def __init__(self, slot):
        self.first_slot = slot
        self.last_slot = slot
        self.flow = deque()       # (slot, signed_lamports, user, is_buy)
        self.prices = deque()     # (slot, price) sampled on trades


class SecondWave:
    def __init__(self):
        self.coins = {}
        self.bought = set()       # every mint ever bought (never re-buy)
        self.kind = {}            # mint -> "mom" | "probe" for open/pending
        self.entry_slot = {}      # mint -> slot the position was first seen
        self.peak_ratio = {}      # mint -> best value/cost seen
        self.mom_count = 0
        self.probe_count = 0
        self.last_mom_slot = -10**9
        self.last_probe_slot = -10**9
        self.start_slot = None

    # -- bookkeeping ------------------------------------------------------
    def _observe(self, state, batch):
        slot = batch["slot"]
        if self.start_slot is None:
            self.start_slot = slot
        for e in batch["events"]:
            mint = e["mint"]
            coin = self.coins.get(mint)
            if coin is None:
                coin = self.coins[mint] = Coin(slot)
            coin.last_slot = slot
            if e["event"] != "TradeEvent":
                continue
            amount = int(e["sol_amount"])
            coin.flow.append((slot, amount if e["is_buy"] else -amount,
                              e["user"], bool(e["is_buy"])))
            curve = state.curves.get(mint)
            if curve is not None and curve.virtual_token_reserves > 0:
                price = curve.virtual_quote_reserves / curve.virtual_token_reserves
                if not coin.prices or coin.prices[-1][0] < slot:
                    coin.prices.append((slot, price))
                else:
                    coin.prices[-1] = (slot, price)
            while coin.flow and coin.flow[0][0] < slot - FLOW_WINDOW:
                coin.flow.popleft()
            while coin.prices and coin.prices[0][0] < slot - PRICE_LOOKBACK - 400:
                coin.prices.popleft()
        # Forget dead coins we do not hold, so memory stays bounded.
        if len(self.coins) > 4000:
            stale = [m for m, c in self.coins.items()
                     if slot - c.last_slot > 6000 and m not in state.positions
                     and m not in self.kind]
            for m in stale:
                del self.coins[m]

    def _flow_stats(self, coin, slot):
        net = 0
        buy_total = 0
        sell_total = 0
        buyers = set()
        biggest_buy = 0
        for fslot, signed, user, is_buy in coin.flow:
            if fslot < slot - FLOW_WINDOW:
                continue
            net += signed
            if is_buy:
                buy_total += signed
                buyers.add(user)
                if signed > biggest_buy:
                    biggest_buy = signed
            else:
                sell_total -= signed
        return net, buy_total, sell_total, len(buyers), biggest_buy

    def _rise(self, coin, slot, price_now):
        """Price now over the oldest snapshot at least ~lookback slots old."""
        target = slot - PRICE_LOOKBACK
        base = None
        for pslot, price in coin.prices:
            if pslot <= target:
                base = price
            else:
                break
        if base is None or base <= 0:
            return None
        return price_now / base

    # -- exits ------------------------------------------------------------
    def _exits(self, state, batch, pending_mints, budget):
        slot = batch["slot"]
        orders = []
        # Adopt positions we have not stamped yet (fill just landed), and
        # drop stamps for positions that are gone.
        for mint in list(self.entry_slot):
            if mint not in state.positions and mint not in pending_mints:
                del self.entry_slot[mint]
                self.peak_ratio.pop(mint, None)
                self.kind.pop(mint, None)
        for mint, holding in state.positions.items():
            if mint not in self.entry_slot:
                self.entry_slot[mint] = slot
                self.peak_ratio[mint] = 1.0
                self.kind.setdefault(mint, "mom")
            if mint in pending_mints or len(orders) >= budget:
                continue
            curve = state.curves.get(mint)
            if curve is None or curve.complete or curve.virtual_token_reserves <= 0:
                continue
            value = holding.token_amount * curve.virtual_quote_reserves // curve.virtual_token_reserves
            if holding.cost_lamports <= 0:
                continue
            ratio = value / holding.cost_lamports
            if ratio > self.peak_ratio[mint]:
                self.peak_ratio[mint] = ratio
            peak = self.peak_ratio[mint]
            held_for = slot - self.entry_slot[mint]
            if self.kind.get(mint) == "probe":
                sell = (ratio <= PROBE_STOP or ratio >= PROBE_TAKE
                        or held_for >= PROBE_MAX_HOLD)
            else:
                sell = (ratio <= STOP_RATIO or ratio >= TAKE_RATIO
                        or (peak >= TRAIL_ARM and ratio <= peak * TRAIL_KEEP)
                        or held_for >= MOM_MAX_HOLD)
            if not sell:
                continue
            # Chunk the sell so one order cannot drain the curve's real SOL.
            token_amount = holding.token_amount
            max_value = int(curve.real_quote_reserves * SELL_CHUNK_SHARE)
            if value > max_value > 0:
                token_amount = max(1, holding.token_amount * max_value // value)
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": token_amount,
                           "max_slippage_bps": SLIPPAGE_BPS})
            pending_mints.add(mint)
        return orders

    # -- entries ----------------------------------------------------------
    def _entries(self, state, batch, pending_mints, budget, free):
        slot = batch["slot"]
        caps = state.hello["caps"]
        tx = state.tx_fee_lamports()
        room = caps["max_open_positions"] - state.committed_position_count()
        if room <= 0 or budget <= 0:
            return [], free
        seen = []
        seen_set = set()
        for e in batch["events"]:
            if e["event"] == "TradeEvent" and e["mint"] not in seen_set:
                seen_set.add(e["mint"])
                seen.append(e["mint"])

        mom_candidates = []
        probe_candidates = []
        for mint in seen:
            if mint in self.bought or mint in pending_mints or mint in state.positions:
                continue
            coin = self.coins.get(mint)
            curve = state.curves.get(mint)
            if coin is None or curve is None or curve.complete:
                continue
            if curve.virtual_token_reserves <= 0:
                continue
            age = slot - coin.first_slot
            cap = state.max_buy_lamports(mint)
            price_now = curve.virtual_quote_reserves / curve.virtual_token_reserves
            rise = self._rise(coin, slot, price_now)

            if (self.mom_count < MOM_MAX_ENTRIES
                    and slot - self.last_mom_slot >= MOM_COOLDOWN
                    and MOM_MIN_AGE <= age <= MOM_MAX_AGE
                    and curve.trades >= MOM_MIN_TRADES
                    and curve.real_quote_reserves >= MOM_MIN_REAL
                    and cap >= MOM_MIN_CAP
                    and rise is not None and rise >= MOM_MIN_RISE):
                net, buy_total, sell_total, buyers, biggest = self._flow_stats(coin, slot)
                if (net >= MOM_MIN_NET and buyers >= MOM_MIN_BUYERS
                        and buy_total >= 2 * sell_total
                        and buy_total > 0
                        and biggest <= MOM_MAX_WHALE_SHARE * buy_total):
                    score = net * rise
                    mom_candidates.append((-score, mint, min(cap, MOM_STAKE)))
                    continue

            if (self.probe_count < PROBE_MAX_ENTRIES
                    and slot - self.last_probe_slot >= PROBE_COOLDOWN
                    and age >= PROBE_MIN_AGE
                    and curve.trades >= PROBE_MIN_TRADES
                    and curve.real_quote_reserves >= PROBE_MIN_REAL
                    and cap >= PROBE_STAKE
                    and rise is not None and rise >= PROBE_MIN_RISE):
                net, buy_total, sell_total, buyers, biggest = self._flow_stats(coin, slot)
                if net >= 0 and buyers >= 2:
                    probe_candidates.append((-curve.real_quote_reserves, mint))

        orders = []
        mom_candidates.sort()
        for _neg_score, mint, amount in mom_candidates:
            if len(orders) >= budget or room <= 0:
                break
            if free < amount + tx:
                break
            orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                           "max_slippage_bps": SLIPPAGE_BPS})
            self.bought.add(mint)
            self.kind[mint] = "mom"
            self.mom_count += 1
            self.last_mom_slot = slot
            free -= amount + tx
            room -= 1
            budget -= 1
            break  # at most one momentum entry per batch

        # Probes only when a slot can be spared for a momentum setup.
        if room >= 2 and budget > 0 and probe_candidates:
            probe_candidates.sort()
            mint = probe_candidates[0][1]
            if free >= PROBE_STAKE + tx:
                orders.append({"side": "buy", "mint": mint,
                               "quote_lamports": PROBE_STAKE,
                               "max_slippage_bps": SLIPPAGE_BPS})
                self.bought.add(mint)
                self.kind[mint] = "probe"
                self.probe_count += 1
                self.last_probe_slot = slot
                free -= PROBE_STAKE + tx
        return orders, free

    def on_batch(self, state, batch):
        self._observe(state, batch)
        pending_mints = {p.order["mint"] for p in state.pending.values()}
        budget = state.hello["caps"]["max_orders_per_batch"]
        orders = self._exits(state, batch, pending_mints, budget)
        entries, _free = self._entries(
            state, batch, pending_mints, budget - len(orders),
            state.free_cash_lamports())
        return orders + entries


_bot = SecondWave()


def on_batch(state, batch):
    return _bot.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bot.run(on_batch)
