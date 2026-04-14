from datamodel import OrderDepth, TradingState, Order
from typing import List, Tuple, Dict
import json
import math

# ═══════════════════════════════════════════════════════════════════════════════
#  PROSPERITY 4 — TUTORIAL ROUND
#  Products : EMERALDS (limit 80)  |  TOMATOES (limit 80)
#
#  KEY FINDINGS FROM DATA ANALYSIS
#  ─────────────────────────────────────────────────────────────────────────────
#  EMERALDS
#    • Fair value = 10 000 (rock-solid, std = 0.72 over 20 000 ticks)
#    • Bot book  : bid 9992 / ask 10008  (half-spread ≈ 8 ticks)
#    • Volume    : 5–15 units per level
#    • Autocorr(lag1)          = -0.49  → strong mean-reversion
#    • Imbalance → next move   = +0.63  → VERY strong predictive signal
#    • Edge: quote inside bot spread at 9999 / 10001, lean using imbalance
#
#  TOMATOES
#    • Fair value drifts slowly (daily std ≈ 14–20 ticks)
#    • Bot book  : half-spread ≈ 6.5 ticks
#    • Volume    : 1–12 units per level
#    • Autocorr(lag1)          = -0.40  → strong mean-reversion
#    • Imbalance → next move   = +0.32  → useful directional signal
#    • Micro-price bias → next = +0.33  → weighted mid is more predictive
#    • Edge: micro-price FV, imbalance + autocorr quote lean, slow EMA anchor
# ═══════════════════════════════════════════════════════════════════════════════


class Trader:

    # ── Position limits ────────────────────────────────────────────────────
    LIMITS: Dict[str, int] = {"EMERALDS": 80, "TOMATOES": 80}

    # ── EMERALDS parameters ────────────────────────────────────────────────
    EM_FV            = 10_000   # true fair value
    EM_EDGE          = 1        # base quote edge: buy@9999, sell@10001
    EM_AUTOCORR      = -0.49    # measured lag-1 autocorrelation
    EM_IMBAL_W       = 2.0      # imbalance signal weight (0.63 corr → strong)
    EM_TAKE_EDGE     = 0        # take bot quote only if strictly better than FV
    EM_DROP_POS      = 60       # beyond this position, drop the unfavourable side
    EM_BB_WINDOW     = 50       # Bollinger rolling window
    EM_BB_K          = 2.0      # Bollinger band multiplier
    EM_BB_NEAR_K     = 0.35     # "near band" threshold as fraction of std
    EM_BB_AGGR_SIZE  = 10       # small aggressive mean-reversion entry size
    EM_RSI_PERIOD    = 14       # RSI period
    EM_RSI_SHIFT_W   = 1.4      # RSI-to-quote-centre shift weight
    EM_DEV_THRESH    = 7.0      # deviation from FV to boost mean-reversion size
    EM_DEV_SIZE      = 8        # base additional size for deviation boost

    # ── TOMATOES parameters ────────────────────────────────────────────────
    TOM_ALPHA_SLOW   = 0.02     # slow EMA alpha (≈99 ticks) — long-run FV
    TOM_ALPHA_FAST   = 0.10     # fast EMA alpha (≈19 ticks) — short-term drift
    TOM_AUTOCORR     = -0.40    # measured lag-1 autocorrelation
    TOM_IMBAL_W      = 1.0      # imbalance signal weight (0.32 corr)
    TOM_MOM_W        = 0.50     # autocorr momentum lean weight
    TOM_INSIDE       = 2        # base ticks inside bot half-spread to quote
    TOM_TAKE_THRESH  = 5.0      # take bot quote only if > N ticks from slow EMA
    TOM_DROP_POS     = 60       # beyond this position, drop the unfavourable side
    TOM_BREAK_WINDOW = 70       # rolling window for breakout high/low
    TOM_BREAK_IMB    = 0.18     # breakout confirmation via imbalance magnitude
    TOM_BREAK_VOL    = 12       # breakout confirmation via top-level volume
    TOM_BREAK_SIZE   = 10       # capped aggressive breakout size
    TOM_BREAK_CROSS  = 1        # cross spread by this many ticks on breakout
    TOM_EMA_X_SHIFT  = 0.9      # quote-centre impulse on EMA crossover
    TOM_MOM_WINDOW   = 4        # short horizon for momentum velocity
    TOM_VEL_W        = 0.25     # momentum contribution into total_shift
    TOM_MOM_STRONG   = 1.8      # velocity threshold for "strong" momentum
    TOM_MOM_AGGR     = 6        # capped extra aggressive size when momentum is strong

    # ── Position skew (inventory management) ──────────────────────────────
    SKEW_START  = 0.40          # skew starts at 40% of limit (pos = 32)
    SKEW_END    = 0.80          # full skew at 80% of limit (pos = 64)
    SKEW_MAX    = 4             # maximum extra ticks of skew

    # ── Persistent memory keys ─────────────────────────────────────────────
    _TES  = "tes"               # tomato slow EMA
    _TEF  = "tef"               # tomato fast EMA
    _TPREV = "tp"               # tomato previous micro-price
    _THIST = "th"               # tomato rolling micro-price history
    _TEDIF = "tdf"              # tomato previous EMA diff for crossover event
    _TBREG = "tbr"              # tomato breakout regime (-1, 0, +1)
    _EHIST = "eh"               # emerald rolling micro-price history

    # ══════════════════════════════════════════════════════════════════════
    def run(self, state: TradingState) -> Tuple[dict, int, str]:

        # ── Load persistent memory ────────────────────────────────────────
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
                orders, mem = self._trade_emeralds(od, pos, limit, state, mem)
                result[product] = orders

            elif product == "TOMATOES":
                mkt = state.market_trades.get("TOMATOES", [])
                orders, mem = self._trade_tomatoes(od, pos, limit, mem, mkt)
                result[product] = orders

        return result, 0, json.dumps(mem)

    # ══════════════════════════════════════════════════════════════════════
    #  EMERALDS
    #  Strategy: passive inside-spread market-making around FV = 10 000
    #  Enhanced: imbalance signal (0.63 corr) shifts our quote centre
    # ══════════════════════════════════════════════════════════════════════
    def _trade_emeralds(
        self,
        od: OrderDepth,
        pos: int,
        limit: int,
        state: TradingState,
        mem: dict,
    ) -> Tuple[List[Order], dict]:

        orders: List[Order] = []
        fv = self.EM_FV

        if not od.buy_orders or not od.sell_orders:
            return orders, mem

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)
        bid_vol  = od.buy_orders[best_bid]
        ask_vol  = abs(od.sell_orders[best_ask])

        # ── Micro-price (volume-weighted mid) ────────────────────────────
        micro = (best_ask * bid_vol + best_bid * ask_vol) / (bid_vol + ask_vol)

        # ── Order book imbalance  (corr = 0.63 with next move) ───────────
        imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol)
        # +imbalance → more buyers → price likely to rise → shift quotes up
        imbal_shift = round(self.EM_IMBAL_W * imbalance)

        # ── Rolling history for Bollinger / RSI (compact in traderData) ───
        hist = self._push_window(mem, self._EHIST, micro, self.EM_BB_WINDOW + self.EM_RSI_PERIOD + 5)

        # ── Bollinger Bands (mean-reversion): near upper → sell, near lower → buy ──
        bb_buy_qty = 0
        bb_sell_qty = 0
        if len(hist) >= self.EM_BB_WINDOW:
            bb_slice = hist[-self.EM_BB_WINDOW:]
            mean = sum(bb_slice) / len(bb_slice)
            std = self._stddev(bb_slice, mean)
            upper = mean + self.EM_BB_K * std
            lower = mean - self.EM_BB_K * std
            near = self.EM_BB_NEAR_K * std

            if std > 0 and micro >= upper - near:
                bb_sell_qty = self.EM_BB_AGGR_SIZE
            elif std > 0 and micro <= lower + near:
                bb_buy_qty = self.EM_BB_AGGR_SIZE

        # ── RSI shift (overbought/oversold) blended into quote centre ─────
        rsi_shift = 0.0
        rsi = self._rsi(hist, self.EM_RSI_PERIOD)
        if rsi is not None:
            # RSI high => lean lower (sell bias), RSI low => lean higher (buy bias)
            rsi_shift = self.EM_RSI_SHIFT_W * (50.0 - rsi) / 25.0

        # ── Position skew  (inventory management) ────────────────────────
        skew = self._position_skew(pos, limit)

        # ── Buy / sell capacity ───────────────────────────────────────────
        buy_cap  = limit - pos
        sell_cap = limit + pos

        # ── Mean-reversion boost: larger size when far from FV ─────────────
        # Negative autocorrelation is strong, so big dislocations get extra reversion size.
        dev = micro - fv
        mr_buy_qty = 0
        mr_sell_qty = 0
        if abs(dev) >= self.EM_DEV_THRESH:
            boost = self.EM_DEV_SIZE + int((abs(dev) - self.EM_DEV_THRESH) / 2)
            if dev > 0:
                mr_sell_qty = boost
            else:
                mr_buy_qty = boost

        # Small, capped aggressive reversion entries (Bollinger + deviation boost).
        extra_buy = bb_buy_qty + mr_buy_qty
        extra_sell = bb_sell_qty + mr_sell_qty
        if extra_buy > 0 and buy_cap > 0:
            qty = min(extra_buy, buy_cap, max(1, ask_vol))
            orders.append(Order("EMERALDS", best_ask, qty))
            buy_cap -= qty
        if extra_sell > 0 and sell_cap > 0:
            qty = min(extra_sell, sell_cap, max(1, bid_vol))
            orders.append(Order("EMERALDS", best_bid, -qty))
            sell_cap -= qty

        # ── Opportunistic takes: grab anything strictly better than FV ───
        for ask in sorted(od.sell_orders):
            if ask >= fv or buy_cap <= 0:
                break
            qty = min(-od.sell_orders[ask], buy_cap)
            orders.append(Order("EMERALDS", ask, qty))
            buy_cap -= qty

        for bid in sorted(od.buy_orders, reverse=True):
            if bid <= fv or sell_cap <= 0:
                break
            qty = min(od.buy_orders[bid], sell_cap)
            orders.append(Order("EMERALDS", bid, -qty))
            sell_cap -= qty

        # ── Compute passive quote prices ─────────────────────────────────
        # imbal_shift > 0 → price going up → raise both prices (buy more
        # aggressively, sell at higher price)
        # skew > 0 → long → lower buy price, raise sell price
        centre_shift = imbal_shift + rsi_shift
        buy_px  = fv - self.EM_EDGE + centre_shift - max(0,  skew)
        sell_px = fv + self.EM_EDGE + centre_shift + max(0, -skew)

        # Safety: keep prices on correct side of FV
        buy_px  = min(int(buy_px),  fv - 1)
        sell_px = max(int(sell_px), fv + 1)

        # ── Drop unfavourable side when position is extreme ───────────────
        # (prevents getting pinned at limit unable to reduce inventory)
        post_buy  = pos < self.EM_DROP_POS    # don't buy more if very long
        post_sell = pos > -self.EM_DROP_POS   # don't sell more if very short

        if post_buy and buy_cap > 0:
            orders.append(Order("EMERALDS", buy_px, buy_cap))

        if post_sell and sell_cap > 0:
            orders.append(Order("EMERALDS", sell_px, -sell_cap))

        return orders, mem

    # ══════════════════════════════════════════════════════════════════════
    #  TOMATOES
    #  Strategy: micro-price market-making with multi-signal quote lean
    #  Signals: slow EMA anchor + fast EMA drift + autocorr + imbalance
    # ══════════════════════════════════════════════════════════════════════
    def _trade_tomatoes(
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

        # ── Micro-price (more predictive than simple mid) ─────────────────
        micro = (best_ask * bid_vol + best_bid * ask_vol) / (bid_vol + ask_vol)

        # ── Update EMAs ───────────────────────────────────────────────────
        ema_slow = mem.get(self._TES, micro)
        ema_fast = mem.get(self._TEF, micro)
        prev     = mem.get(self._TPREV, micro)

        ema_slow = self.TOM_ALPHA_SLOW * micro + (1 - self.TOM_ALPHA_SLOW) * ema_slow
        ema_fast = self.TOM_ALPHA_FAST * micro + (1 - self.TOM_ALPHA_FAST) * ema_fast

        mem[self._TES]   = ema_slow
        mem[self._TEF]   = ema_fast
        mem[self._TPREV] = micro

        # Maintain compact rolling history for breakout/momentum signals.
        hist = self._push_window(mem, self._THIST, micro, self.TOM_BREAK_WINDOW + 10)

        # ── Fair value: micro anchored toward slow EMA ────────────────────
        fv = 0.75 * micro + 0.25 * ema_slow

        # ── Signal 1: autocorrelation lean (-0.40) ────────────────────────
        # price just went UP → expect DOWN → shift quotes downward
        last_move    = micro - prev
        autocorr_adj = self.TOM_AUTOCORR * last_move * self.TOM_MOM_W

        # ── Signal 2: order book imbalance (corr = 0.32) ──────────────────
        imbalance    = (bid_vol - ask_vol) / (bid_vol + ask_vol)
        imbal_adj    = self.TOM_IMBAL_W * imbalance

        # ── Signal 3: fast vs slow EMA drift ─────────────────────────────
        # fast EMA above slow EMA → upward drift → lean quotes higher
        ema_drift    = (ema_fast - ema_slow) * 0.3

        # ── Signal 3b: EMA crossover impulse (quote-centre shift only) ────
        ema_diff = ema_fast - ema_slow
        prev_diff = mem.get(self._TEDIF, ema_diff)
        cross_adj = 0.0
        if prev_diff <= 0 < ema_diff:
            cross_adj = self.TOM_EMA_X_SHIFT
        elif prev_diff >= 0 > ema_diff:
            cross_adj = -self.TOM_EMA_X_SHIFT
        mem[self._TEDIF] = ema_diff

        # ── Signal 4: market trade aggression ─────────────────────────────
        buy_pressure  = sum(t.quantity for t in mkt_trades
                            if t.price >= best_ask)
        sell_pressure = sum(t.quantity for t in mkt_trades
                            if t.price <= best_bid)
        aggression_adj = 0.3 * (buy_pressure - sell_pressure)

        # ── Signal 5: short-term momentum (velocity) blended into shift ───
        velocity = 0.0
        if len(hist) > self.TOM_MOM_WINDOW:
            velocity = (micro - hist[-1 - self.TOM_MOM_WINDOW]) / self.TOM_MOM_WINDOW
        momentum_adj = self.TOM_VEL_W * velocity

        # ── Combined quote centre ─────────────────────────────────────────
        # All signals shift both quote prices in the same direction,
        # reflecting our updated belief of where fair value really is.
        total_shift = autocorr_adj + imbal_adj + ema_drift + cross_adj + aggression_adj + momentum_adj

        # ── Position skew ─────────────────────────────────────────────────
        skew = self._position_skew(pos, limit)

        # ── Quote prices ──────────────────────────────────────────────────
        inside  = self.TOM_INSIDE
        buy_px  = int(fv - inside + total_shift - max(0,  skew))
        sell_px = int(fv + inside + total_shift + max(0, -skew))

        # Safety: always straddle current fair value
        buy_px  = min(buy_px,  int(fv))
        sell_px = max(sell_px, int(fv) + 1)

        # Quotes must also stay inside the bot spread to attract flow
        buy_px  = min(buy_px,  best_ask - 1)
        sell_px = max(sell_px, best_bid + 1)

        # ── Buy / sell capacity ───────────────────────────────────────────
        buy_cap  = limit - pos
        sell_cap = limit + pos

        # ── Breakout strategy: confirmed range breaks with small aggressive entries ──
        # Trigger only on regime transition to avoid repeated order spam.
        breakout_buy = False
        breakout_sell = False
        if len(hist) > self.TOM_BREAK_WINDOW:
            prev_window = hist[-1 - self.TOM_BREAK_WINDOW:-1]
            recent_high = max(prev_window)
            recent_low = min(prev_window)
            depth_vol = bid_vol + ask_vol
            confirm_buy = imbalance > self.TOM_BREAK_IMB and depth_vol >= self.TOM_BREAK_VOL
            confirm_sell = imbalance < -self.TOM_BREAK_IMB and depth_vol >= self.TOM_BREAK_VOL

            regime = 1 if micro > recent_high else (-1 if micro < recent_low else 0)
            prev_regime = mem.get(self._TBREG, 0)
            breakout_buy = regime == 1 and prev_regime != 1 and confirm_buy
            breakout_sell = regime == -1 and prev_regime != -1 and confirm_sell
            mem[self._TBREG] = regime

        # Momentum aggressiveness kicker (directional and capped).
        strong_up = velocity > self.TOM_MOM_STRONG
        strong_down = velocity < -self.TOM_MOM_STRONG

        if breakout_buy and buy_cap > 0:
            qty = min(self.TOM_BREAK_SIZE, buy_cap, max(1, ask_vol))
            orders.append(Order("TOMATOES", best_ask + self.TOM_BREAK_CROSS, qty))
            buy_cap -= qty
        if breakout_sell and sell_cap > 0:
            qty = min(self.TOM_BREAK_SIZE, sell_cap, max(1, bid_vol))
            orders.append(Order("TOMATOES", best_bid - self.TOM_BREAK_CROSS, -qty))
            sell_cap -= qty

        if strong_up and imbalance > 0 and buy_cap > 0:
            qty = min(self.TOM_MOM_AGGR, buy_cap)
            orders.append(Order("TOMATOES", best_ask, qty))
            buy_cap -= qty
        if strong_down and imbalance < 0 and sell_cap > 0:
            qty = min(self.TOM_MOM_AGGR, sell_cap)
            orders.append(Order("TOMATOES", best_bid, -qty))
            sell_cap -= qty

        # ── Opportunistic takes: grab clear mispricings vs slow EMA ───────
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

        # ── Drop unfavourable side when position is extreme ───────────────
        post_buy  = pos < self.TOM_DROP_POS
        post_sell = pos > -self.TOM_DROP_POS

        # ── Passive quotes ────────────────────────────────────────────────
        if post_buy and buy_cap > 0:
            orders.append(Order("TOMATOES", buy_px, buy_cap))

        if post_sell and sell_cap > 0:
            orders.append(Order("TOMATOES", sell_px, -sell_cap))

        return orders, mem

    # ══════════════════════════════════════════════════════════════════════
    #  HELPERS
    # ══════════════════════════════════════════════════════════════════════
    def _position_skew(self, pos: int, limit: int) -> float:
        """
        Returns a signed skew in [-SKEW_MAX, +SKEW_MAX].
        Positive  → we are long  → lower buy price, raise sell price.
        Negative  → we are short → raise buy price, lower sell price.
        Magnitude grows linearly from SKEW_START to SKEW_END fraction of limit.
        """
        frac  = abs(pos) / limit
        start = self.SKEW_START
        end   = self.SKEW_END

        if frac <= start:
            mag = 0.0
        elif frac >= end:
            mag = float(self.SKEW_MAX)
        else:
            mag = self.SKEW_MAX * (frac - start) / (end - start)

        return mag * (1 if pos > 0 else -1)

    def _push_window(self, mem: dict, key: str, value: float, maxlen: int) -> list:
        """Append value and trim list to maxlen for compact traderData memory."""
        arr = mem.get(key, [])
        if not isinstance(arr, list):
            arr = []
        arr.append(value)
        if len(arr) > maxlen:
            arr = arr[-maxlen:]
        mem[key] = arr
        return arr

    def _stddev(self, values: list, mean: float) -> float:
        if not values:
            return 0.0
        var = sum((x - mean) * (x - mean) for x in values) / len(values)
        return math.sqrt(max(0.0, var))

    def _rsi(self, prices: list, period: int) -> float:
        if len(prices) < period + 1:
            return None
        gains = 0.0
        losses = 0.0
        start = len(prices) - period
        for i in range(start, len(prices)):
            delta = prices[i] - prices[i - 1]
            if delta > 0:
                gains += delta
            else:
                losses -= delta
        avg_gain = gains / period
        avg_loss = losses / period
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))
