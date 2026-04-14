from datamodel import OrderDepth, TradingState, Order
from typing import List, Tuple, Dict
import json

# ═══════════════════════════════════════════════════════════════════════════════
#  PROSPERITY 4 — TUTORIAL ROUND  v3  (EMERALDS + TOMATOES, limits ±80)
#
#  KEY INSIGHT FROM BACKTESTING:
#  ─────────────────────────────────────────────────────────────────────────────
#  v1 mistake: quoting at FV±1 (9999/10001) → earned only 1 tick each way
#  v2 mistake: directional Tomatoes layer → churn losses (autocorr=-0.40 kills it)
#              also dropping quotes at ±60 → missed fills when near limit
#
#  v3 CORE PRINCIPLES:
#  1. EMERALDS  → quote at 9993 / 10007 (just inside bot 9992/10008)
#                 earn 7 ticks each way.  NEVER DROP EITHER SIDE.
#
#  2. TOMATOES  → quote at bot_bid+1 / bot_ask-1 (just inside bot spread ~6.5t)
#                 earn ~5.5 ticks each way.  NEVER DROP EITHER SIDE.
#
#  3. POSITION CYCLING — the key to more fills:
#     Instead of dropping one side (which kills fill rate), use AGGRESSIVE
#     two-sided skew that starts early (pos=16) and reaches 6 ticks at pos=64.
#     This nudges the inventory back without ever going dark on a side.
#     Both sides stay live → bots can always hit us → maximum fills.
#
#  4. SIGNALS on top of base quotes:
#     • Imbalance (0.63 corr Emeralds, 0.32 corr Tomatoes): shifts centre
#     • Autocorr lean (-0.40): after up-tick lean quotes down, vice versa
#     • EMA drift: slow/fast EMA gap nudges quote centre vs long-run FV
# ═══════════════════════════════════════════════════════════════════════════════


class Trader:

    # ── Limits ─────────────────────────────────────────────────────────────
    LIMITS: Dict[str, int] = {"EMERALDS": 80, "TOMATOES": 80}

    # ── EMERALDS ───────────────────────────────────────────────────────────
    EM_FV        = 10_000
    EM_BOT_BID   = 9_992
    EM_BOT_ASK   = 10_008
    EM_BUY_PX    = 9_993    # = BOT_BID + 1  →  earn 7 ticks from FV
    EM_SELL_PX   = 10_007   # = BOT_ASK - 1  →  earn 7 ticks from FV
    EM_IMBAL_W   = 2.0      # imbalance weight (0.63 corr → strong)

    # ── TOMATOES ───────────────────────────────────────────────────────────
    TOM_ALPHA_SLOW = 0.02   # slow EMA  α≈99 ticks  — long-run anchor
    TOM_ALPHA_FAST = 0.08   # fast EMA  α≈24 ticks  — short-term centre
    TOM_AUTOCORR   = -0.40  # measured lag-1 autocorr
    TOM_MOM_W      = 0.6    # autocorr lean weight
    TOM_IMBAL_W    = 1.0    # imbalance weight (0.32 corr)
    TOM_DRIFT_W    = 0.5    # fast vs slow EMA drift weight
    TOM_AGGR_W     = 0.4    # market-trade aggression weight

    # ── Shared skew parameters (BOTH products) ─────────────────────────────
    # Skew kicks in EARLY at 20% of limit (pos=16)
    # Reaches max at 80% of limit (pos=64)
    # Max = 6 ticks → strong enough to cycle inventory fast
    # BUT never drops a side → always quoting both ways → maximum fills
    SKEW_START = 0.20
    SKEW_END   = 0.80
    SKEW_MAX   = 6

    # ── Opportunistic take threshold ──────────────────────────────────────
    TOM_TAKE_THRESH = 4.0   # grab Tomatoes if >4 ticks from slow EMA

    # ── Memory keys ────────────────────────────────────────────────────────
    _TES   = "tes"
    _TEF   = "tef"
    _TPREV = "tp"

    # ══════════════════════════════════════════════════════════════════════
    def run(self, state: TradingState) -> Tuple[dict, int, str]:
        mem: dict = {}
        if state.traderData:
            try:
                mem = json.loads(state.traderData)
            except Exception:
                mem = {}

        result: dict = {}

        for product, od in state.order_depths.items():
            pos   = state.position.get(product, 0)
            limit = self.LIMITS.get(product, 80)

            if product == "EMERALDS":
                result[product] = self._emeralds(od, pos, limit)

            elif product == "TOMATOES":
                mkt = state.market_trades.get("TOMATOES", [])
                result[product], mem = self._tomatoes(od, pos, limit, mem, mkt)

        return result, 0, json.dumps(mem)

    # ══════════════════════════════════════════════════════════════════════
    #  EMERALDS
    #  Quote 9993 / 10007 always. Imbalance signal shifts centre ±2 ticks.
    #  Skew starts at pos=16 and reaches 6 ticks at pos=64.
    #  BOTH sides always active — never dark.
    # ══════════════════════════════════════════════════════════════════════
    def _emeralds(self, od: OrderDepth, pos: int, limit: int) -> List[Order]:
        orders: List[Order] = []

        if not od.buy_orders or not od.sell_orders:
            return orders

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)
        bid_vol  = od.buy_orders[best_bid]
        ask_vol  = abs(od.sell_orders[best_ask])
        tot_vol  = bid_vol + ask_vol

        # ── Signals ───────────────────────────────────────────────────────
        imbalance   = (bid_vol - ask_vol) / tot_vol if tot_vol > 0 else 0
        imbal_shift = round(self.EM_IMBAL_W * imbalance)  # −2 to +2 ticks

        # ── Inventory skew ────────────────────────────────────────────────
        skew = self._skew(pos, limit)  # +ve=long, −ve=short

        # ── Quote prices ──────────────────────────────────────────────────
        # Long inventory: lower buy (less eager), raise sell (push out)
        # Short inventory: raise buy (more eager), lower sell (push out)
        buy_px  = self.EM_BUY_PX  + imbal_shift - max(0,  skew)
        sell_px = self.EM_SELL_PX + imbal_shift + max(0, -skew)

        # Hard clamp: stay between bot quotes, never cross FV
        buy_px  = max(self.EM_BOT_BID + 1, min(int(buy_px),  self.EM_FV - 1))
        sell_px = min(self.EM_BOT_ASK - 1, max(int(sell_px), self.EM_FV + 1))

        buy_cap  = limit - pos
        sell_cap = limit + pos

        # ── Opportunistic: grab anything strictly inside FV ───────────────
        for ask in sorted(od.sell_orders):
            if ask >= self.EM_FV or buy_cap <= 0:
                break
            qty = min(-od.sell_orders[ask], buy_cap)
            orders.append(Order("EMERALDS", ask, qty))
            buy_cap -= qty

        for bid in sorted(od.buy_orders, reverse=True):
            if bid <= self.EM_FV or sell_cap <= 0:
                break
            qty = min(od.buy_orders[bid], sell_cap)
            orders.append(Order("EMERALDS", bid, -qty))
            sell_cap -= qty

        # ── Passive quotes — ALWAYS POST BOTH SIDES ───────────────────────
        # Skew makes one side less attractive but never silences it.
        # This ensures bots can always fill us → maximum total fills.
        if buy_cap > 0:
            orders.append(Order("EMERALDS", buy_px, buy_cap))

        if sell_cap > 0:
            orders.append(Order("EMERALDS", sell_px, -sell_cap))

        return orders

    # ══════════════════════════════════════════════════════════════════════
    #  TOMATOES
    #  Quote bot_bid+1 / bot_ask-1.  Four signals shift the centre.
    #  Skew same as Emeralds — both sides always live.
    #  Opportunistic takes only when price is clearly far from EMA.
    # ══════════════════════════════════════════════════════════════════════
    def _tomatoes(
        self,
        od: OrderDepth,
        pos: int,
        limit: int,
        mem: dict,
        mkt_trades: list,
    ) -> Tuple[List[Order], dict]:

        orders: List[Order] = []

        if not od.buy_orders or not od.sell_orders:
            return orders, mem

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)
        bid_vol  = od.buy_orders[best_bid]
        ask_vol  = abs(od.sell_orders[best_ask])
        tot_vol  = bid_vol + ask_vol

        # ── Micro-price ───────────────────────────────────────────────────
        micro = ((best_ask * bid_vol + best_bid * ask_vol) / tot_vol
                 if tot_vol > 0 else (best_bid + best_ask) / 2.0)

        # ── EMA updates ───────────────────────────────────────────────────
        ema_slow = mem.get(self._TES,  micro)
        ema_fast = mem.get(self._TEF,  micro)
        prev     = mem.get(self._TPREV, micro)

        ema_slow = self.TOM_ALPHA_SLOW * micro + (1 - self.TOM_ALPHA_SLOW) * ema_slow
        ema_fast = self.TOM_ALPHA_FAST * micro + (1 - self.TOM_ALPHA_FAST) * ema_fast

        mem[self._TES]   = ema_slow
        mem[self._TEF]   = ema_fast
        mem[self._TPREV] = micro

        # ── Signals ───────────────────────────────────────────────────────
        last_move   = micro - prev
        autocorr_adj = self.TOM_AUTOCORR * last_move * self.TOM_MOM_W
        imbalance    = (bid_vol - ask_vol) / tot_vol if tot_vol > 0 else 0
        imbal_adj    = self.TOM_IMBAL_W * imbalance
        drift_adj    = (ema_fast - ema_slow) * self.TOM_DRIFT_W
        buy_p  = sum(t.quantity for t in mkt_trades if t.price >= best_ask)
        sell_p = sum(t.quantity for t in mkt_trades if t.price <= best_bid)
        aggr_adj = self.TOM_AGGR_W * (buy_p - sell_p)

        # Total shift applied symmetrically to both quotes
        shift = autocorr_adj + imbal_adj + drift_adj + aggr_adj

        # ── Inventory skew ────────────────────────────────────────────────
        skew = self._skew(pos, limit)

        # ── Quote prices ──────────────────────────────────────────────────
        buy_px  = int(best_bid + 1 + shift - max(0,  skew))
        sell_px = int(best_ask - 1 + shift + max(0, -skew))

        # Must straddle fair value and stay inside bot spread
        fv = 0.7 * micro + 0.3 * ema_slow
        buy_px  = min(buy_px,  int(fv),     best_ask - 1)
        sell_px = max(sell_px, int(fv) + 1, best_bid + 1)

        buy_cap  = limit - pos
        sell_cap = limit + pos

        # ── Opportunistic takes vs slow EMA ───────────────────────────────
        for ask in sorted(od.sell_orders):
            if ask > ema_slow - self.TOM_TAKE_THRESH or buy_cap <= 0:
                break
            qty = min(-od.sell_orders[ask], buy_cap)
            orders.append(Order("TOMATOES", ask, qty))
            buy_cap -= qty

        for bid in sorted(od.buy_orders, reverse=True):
            if bid < ema_slow + self.TOM_TAKE_THRESH or sell_cap <= 0:
                break
            qty = min(od.buy_orders[bid], sell_cap)
            orders.append(Order("TOMATOES", bid, -qty))
            sell_cap -= qty

        # ── Passive quotes — ALWAYS POST BOTH SIDES ───────────────────────
        if buy_cap > 0:
            orders.append(Order("TOMATOES", buy_px, buy_cap))

        if sell_cap > 0:
            orders.append(Order("TOMATOES", sell_px, -sell_cap))

        return orders, mem

    # ══════════════════════════════════════════════════════════════════════
    #  SKEW HELPER
    #  Returns signed skew in [−SKEW_MAX, +SKEW_MAX].
    #  +ve = long → lower buy px, raise sell px (push inventory down).
    #  −ve = short → raise buy px, lower sell px (push inventory up).
    #  Kicks in at SKEW_START fraction of limit, max at SKEW_END fraction.
    # ══════════════════════════════════════════════════════════════════════
    def _skew(self, pos: int, limit: int) -> float:
        frac = abs(pos) / limit
        if frac <= self.SKEW_START:
            mag = 0.0
        elif frac >= self.SKEW_END:
            mag = float(self.SKEW_MAX)
        else:
            mag = self.SKEW_MAX * (frac - self.SKEW_START) / (self.SKEW_END - self.SKEW_START)
        return mag * (1 if pos > 0 else -1)