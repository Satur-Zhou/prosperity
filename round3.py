# Fused strategy generated from:
# - HYDROGEL_PACK engine: /Users/jin/Downloads/478369/478369.py
# - Velvet/option futures framework: /Users/jin/Downloads/450674/450674.py
#
# The HydrogelEngine below intentionally preserves the 478369 Hydro trading logic.

import collections
import math
from collections import deque
from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List, Tuple

class HydrogelEngine:
    """
    HYDROGEL_PACK high-fill early engine.

    Goal:
        1. Enter early.
        2. Actually get fills early.
        3. Avoid early directional betting.
        4. Make early PnL from spread capture / queue priority.
        5. Add small alpha only after enough history.

    Key design:
        EARLY:
            - quote at best_bid + 1 and best_ask - 1
            - low inventory limit
            - no strong directional target
            - small probing taker only when spread is very tight and inventory is small
        MID/LATE:
            - maker first
            - alpha skew only as quote bias
            - inventory reduction when wrong-way
    """

    PRODUCT = "HYDROGEL_PACK"
    LIMIT = 100

    # ==========================
    # Phases
    # ==========================
    EARLY_END = 55
    MID_END = 105

    # ==========================
    # History
    # ==========================
    HIST_WINDOW = 300
    SHORT_WIN = 5
    LONG_WIN = 45
    MEAN_WIN = 75
    MOM_WIN = 4
    VOL_WIN = 28

    # ==========================
    # Early engine
    # ==========================
    EARLY_INV_LIMIT = 26
    EARLY_SIZE = 16
    EARLY_REDUCE_SIZE = 22

    # If spread is too narrow, use tiny taker probe.
    PROBE_SPREAD = 2
    PROBE_SIZE = 4
    PROBE_INV_LIMIT = 12

    # Direction filter for early quoting.
    EARLY_MOM_FILTER = 2.2

    # ==========================
    # Mid / late
    # ==========================
    MID_INV_LIMIT = 48
    LATE_INV_LIMIT = 68

    MID_SIZE = 18
    LATE_SIZE = 22

    # Alpha weights: deliberately modest.
    W_REV = 0.70
    W_IMB = 1.25
    W_MOM = 0.35
    ALPHA_CLIP = 4.0

    # ==========================
    # Quote control
    # ==========================
    MAX_QUOTE_SPREAD = 46
    MIN_QUOTE_SPREAD = 1

    BASE_HALF = 3.0
    SPREAD_HALF_MULT = 0.16

    INV_SKEW_EARLY = 0.55
    INV_SKEW_MID = 0.34
    INV_SKEW_LATE = 0.25

    # ==========================
    # Risk
    # ==========================
    REDUCE_POS = 38
    REDUCE_SIZE = 26

    DANGER_POS = 78
    DANGER_REDUCE = 52

    MAX_TAKE_SPREAD = 18

    def __init__(self):
        self.mid_hist = collections.deque(maxlen=self.HIST_WINDOW)

    # --------------------------
    # Helpers
    # --------------------------
    def phase(self):
        n = len(self.mid_hist)
        if n < self.EARLY_END:
            return "EARLY"
        if n < self.MID_END:
            return "MID"
        return "LATE"

    def best_prices(self, depth: OrderDepth):
        if not depth.buy_orders or not depth.sell_orders:
            return None

        best_bid = max(depth.buy_orders.keys())
        best_ask = min(depth.sell_orders.keys())
        bid_vol = abs(depth.buy_orders.get(best_bid, 0))
        ask_vol = abs(depth.sell_orders.get(best_ask, 0))

        mid = (best_bid + best_ask) / 2.0
        spread = best_ask - best_bid
        return best_bid, best_ask, mid, spread, bid_vol, ask_vol

    def arr_last(self, n):
        if not self.mid_hist:
            return []
        return list(self.mid_hist)[-n:] if len(self.mid_hist) >= n else list(self.mid_hist)

    def mean_last(self, n):
        arr = self.arr_last(n)
        if not arr:
            return None
        return sum(arr) / len(arr)

    def std_last(self, n):
        arr = self.arr_last(n)
        if not arr:
            return 1.0
        mu = sum(arr) / len(arr)
        var = sum((x - mu) ** 2 for x in arr) / len(arr)
        return max(1.0, math.sqrt(var))

    def range_last(self, n):
        arr = self.arr_last(n)
        if not arr:
            return 0.0
        return max(arr) - min(arr)

    def clamp(self, x, lo, hi):
        return max(lo, min(hi, x))

    def add_order(self, orders, price, qty):
        if qty != 0:
            orders.append(Order(self.PRODUCT, int(round(price)), int(qty)))

    # --------------------------
    # Small signal helpers
    # --------------------------
    def short_momentum(self, mid):
        if len(self.mid_hist) < self.MOM_WIN:
            return 0.0
        std = self.std_last(self.MEAN_WIN)
        past = list(self.mid_hist)[-self.MOM_WIN]
        return (mid - past) / std

    def compute_alpha(self, mid, bid_vol, ask_vol):
        mean = self.mean_last(self.MEAN_WIN)
        std = self.std_last(self.MEAN_WIN)

        rev = 0.0
        if mean is not None:
            rev = -((mid - mean) / std)

        imb = 0.0
        denom = bid_vol + ask_vol
        if denom > 0:
            imb = (bid_vol - ask_vol) / denom

        mom = self.short_momentum(mid)

        alpha = self.W_REV * rev + self.W_IMB * imb + self.W_MOM * mom
        return self.clamp(alpha, -self.ALPHA_CLIP, self.ALPHA_CLIP)

    def params(self):
        ph = self.phase()
        if ph == "EARLY":
            return self.EARLY_SIZE, self.EARLY_INV_LIMIT, self.INV_SKEW_EARLY
        if ph == "MID":
            return self.MID_SIZE, self.MID_INV_LIMIT, self.INV_SKEW_MID
        return self.LATE_SIZE, self.LATE_INV_LIMIT, self.INV_SKEW_LATE

    # --------------------------
    # Early high-fill engine
    # --------------------------
    def early_engine(self, orders, best_bid, best_ask, mid, spread, pos):
        """
        Early phase:
            high fill rate, low inventory limit.
        """
        if not (self.MIN_QUOTE_SPREAD <= spread <= self.MAX_QUOTE_SPREAD):
            return

        mom = self.short_momentum(mid)

        # If one direction is sharply moving, avoid providing the adverse side.
        allow_buy = pos < self.EARLY_INV_LIMIT
        allow_sell = pos > -self.EARLY_INV_LIMIT

        if mom < -self.EARLY_MOM_FILTER:
            # sharp short momentum: avoid buying into falling knife unless covering short
            allow_buy = pos < -8
        elif mom > self.EARLY_MOM_FILTER:
            # sharp long momentum: avoid selling into spike unless reducing long
            allow_sell = pos > 8

        # If inventory is already biased, focus on reducing.
        if pos > self.EARLY_INV_LIMIT * 0.65:
            allow_buy = False
            allow_sell = True
        elif pos < -self.EARLY_INV_LIMIT * 0.65:
            allow_sell = False
            allow_buy = True

        # Quote directly inside / at best to maximize fills.
        bid_price = min(best_bid + 1, best_ask - 1)
        ask_price = max(best_ask - 1, best_bid + 1)

        buy_qty = min(self.EARLY_SIZE, self.LIMIT - pos, max(0, self.EARLY_INV_LIMIT - pos))
        sell_qty = min(self.EARLY_SIZE, self.LIMIT + pos, max(0, self.EARLY_INV_LIMIT + pos))

        # If position needs reducing, increase reducing-side size.
        if pos > 10:
            sell_qty = min(self.EARLY_SIZE + 8, self.LIMIT + pos, self.EARLY_INV_LIMIT + pos)
        elif pos < -10:
            buy_qty = min(self.EARLY_SIZE + 8, self.LIMIT - pos, self.EARLY_INV_LIMIT - pos)

        # Tiny taker probe only when spread is too tight and inventory is small.
        # This prevents total inactivity when quotes do not get filled.
        if spread <= self.PROBE_SPREAD and abs(pos) <= self.PROBE_INV_LIMIT:
            if mom > 0.6:
                qty = min(self.PROBE_SIZE, self.LIMIT - pos)
                if qty > 0:
                    self.add_order(orders, best_ask, qty)
                    return
            elif mom < -0.6:
                qty = min(self.PROBE_SIZE, self.LIMIT + pos)
                if qty > 0:
                    self.add_order(orders, best_bid, -qty)
                    return

        if allow_buy and buy_qty > 0:
            self.add_order(orders, bid_price, buy_qty)

        if allow_sell and sell_qty > 0:
            self.add_order(orders, ask_price, -sell_qty)

    # --------------------------
    # Mid / late maker-alpha engine
    # --------------------------
    def maker_alpha_engine(self, orders, best_bid, best_ask, mid, spread, bid_vol, ask_vol, pos):
        if not (self.MIN_QUOTE_SPREAD <= spread <= self.MAX_QUOTE_SPREAD):
            return

        size, inv_limit, inv_skew_k = self.params()
        alpha = self.compute_alpha(mid, bid_vol, ask_vol)

        # Inventory reduction first.
        if pos > self.REDUCE_POS and alpha < -0.8:
            self.add_order(orders, best_bid, -min(pos, self.REDUCE_SIZE))
            return
        if pos < -self.REDUCE_POS and alpha > 0.8:
            self.add_order(orders, best_ask, min(-pos, self.REDUCE_SIZE))
            return

        inv_skew = inv_skew_k * pos
        fair = mid + 0.45 * alpha - inv_skew

        half = self.BASE_HALF + self.SPREAD_HALF_MULT * spread
        vol = self.range_last(self.VOL_WIN)
        if vol > 38:
            half *= 1.18
        half = max(1.4, min(9.5, half))

        # Default: close to touch when alpha/inventory wants that side.
        bid_price = min(best_bid + 1, fair - half)
        ask_price = max(best_ask - 1, fair + half)

        if alpha > 1.1:
            bid_price = min(best_bid + 1, best_ask - 1)
        elif alpha < -1.1:
            ask_price = max(best_ask - 1, best_bid + 1)

        allow_buy = pos < inv_limit
        allow_sell = pos > -inv_limit

        buy_size = size + (5 if alpha > 1.0 else 0)
        sell_size = size + (5 if alpha < -1.0 else 0)

        buy_qty = min(buy_size, self.LIMIT - pos, max(0, inv_limit - pos))
        sell_qty = min(sell_size, self.LIMIT + pos, max(0, inv_limit + pos))

        # If inventory biased, stop adding and quote reducing side.
        if pos > inv_limit * 0.75:
            allow_buy = False
            sell_qty = min(sell_size + 8, self.LIMIT + pos)
        elif pos < -inv_limit * 0.75:
            allow_sell = False
            buy_qty = min(buy_size + 8, self.LIMIT - pos)

        if allow_buy and buy_qty > 0:
            self.add_order(orders, bid_price, buy_qty)
        if allow_sell and sell_qty > 0:
            self.add_order(orders, ask_price, -sell_qty)

    # --------------------------
    # Main
    # --------------------------
    def run(self, state: TradingState):
        result = {}

        if self.PRODUCT not in state.order_depths:
            return result, 0, ""

        data = self.best_prices(state.order_depths[self.PRODUCT])
        if data is None:
            return result, 0, ""

        best_bid, best_ask, mid, spread, bid_vol, ask_vol = data
        pos = state.position.get(self.PRODUCT, 0)
        orders = []

        # Seed only one tick.
        if len(self.mid_hist) < 1:
            self.mid_hist.append(mid)
            return result, 0, ""

        # Emergency reduction.
        if abs(pos) >= self.DANGER_POS:
            if pos > 0:
                self.add_order(orders, best_bid, -min(pos, self.DANGER_REDUCE))
            else:
                self.add_order(orders, best_ask, min(-pos, self.DANGER_REDUCE))

            result[self.PRODUCT] = orders
            self.mid_hist.append(mid)
            return result, 0, ""

        if self.phase() == "EARLY":
            self.early_engine(orders, best_bid, best_ask, mid, spread, pos)
        else:
            self.maker_alpha_engine(orders, best_bid, best_ask, mid, spread, bid_vol, ask_vol, pos)

        if orders:
            result[self.PRODUCT] = orders

        self.mid_hist.append(mid)
        return result, 0, ""


class Trader:
    SPOT_PRODUCT = "VELVETFRUIT_EXTRACT"
    HYDROGEL_PRODUCT = "HYDROGEL_PACK"
    OPTION_PREFIX = "VEV_"

    POSITION_LIMITS = {
        HYDROGEL_PRODUCT: 200,
        SPOT_PRODUCT: 200,
        "VEV_4000": 300,
        "VEV_4500": 300,
        "VEV_5000": 300,
        "VEV_5100": 300,
        "VEV_5200": 300,
        "VEV_5300": 300,
        "VEV_5400": 300,
        "VEV_5500": 300,
        "VEV_6000": 300,
        "VEV_6500": 300,
    }

    # Round 3 official day runs on 0..999900 timestamps; sandbox logs are 1/10 scale.
    ROUND3_TTE_DAYS = 5.0
    DAY_TICKS = 1000000.0
    DAYS_PER_YEAR = 365.0

    # Opening implied vols in the log cluster around 25%-28%, not 135%.
    SIGMA = 0.27

    MAX_OPTION_POS = 60
    MAX_FAR_OTM_POS = 20
    OPTION_CLIP = 15
    MAX_ABS_OPTION_DELTA = 90.0
    IV_SMOOTHING_WINDOW = 25

    HYDROGEL_INTERNAL_CAP = 120
    HYDROGEL_CLIP = 12
    HYDROGEL_ML_WEIGHT = 0.75
    HYDROGEL_TREND_GUARD = 7.5

    SPOT_INTERNAL_CAP = 90
    SPOT_CLIP = 10
    SPOT_HEDGE_DEADBAND = 12
    SPOT_HEDGE_CLIP = 16

    def __init__(self):
        self.hydrogel_mids = deque(maxlen=200)
        self.hydrogel_imbalance = deque(maxlen=4)
        self.spot_mids = deque(maxlen=200)
        self.spot_imbalance = deque(maxlen=4)
        self.iv_history = deque(maxlen=self.IV_SMOOTHING_WINDOW)
        self.hydrogel_engine = HydrogelEngine()

    def norm_cdf(self, x: float) -> float:
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    def calc_bs_call(self, S: float, K: float, T: float, sigma: float):
        if T <= 0 or S <= 0:
            return max(0.0, S - K), (1.0 if S > K else 0.0)
        d1 = (math.log(S / K) + (0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        fv = S * self.norm_cdf(d1) - K * self.norm_cdf(d2)
        delta = self.norm_cdf(d1)
        return fv, delta

    def implied_vol_call(self, S: float, K: float, T: float, price: float):
        intrinsic = max(0.0, S - K)
        if T <= 0 or S <= 0 or price <= intrinsic + 0.25:
            return None

        low, high = 0.01, 1.50
        for _ in range(24):
            mid = (low + high) / 2.0
            fair, _ = self.calc_bs_call(S, K, T, mid)
            if fair < price:
                low = mid
            else:
                high = mid
        return (low + high) / 2.0

    def median(self, values: List[float]) -> float:
        ordered = sorted(values)
        n = len(ordered)
        if n == 0:
            return self.SIGMA
        mid = n // 2
        if n % 2:
            return ordered[mid]
        return (ordered[mid - 1] + ordered[mid]) / 2.0

    def calibrated_sigma(self, state: TradingState, spot_mid: float, t_years: float) -> float:
        ivs = []
        for product, order_depth in state.order_depths.items():
            if not product.startswith(self.OPTION_PREFIX):
                continue
            top = self.best_bid_ask(order_depth)
            if top is None:
                continue
            strike = float(product.replace(self.OPTION_PREFIX, ""))
            best_bid, best_ask, _, _ = top
            mid_price = (best_bid + best_ask) / 2.0

            # Deep ITM and 0/1 tick options carry little useful vol information.
            moneyness = strike / spot_mid
            if mid_price < 3.0 or moneyness < 0.92 or moneyness > 1.08:
                continue

            iv = self.implied_vol_call(spot_mid, strike, t_years, mid_price)
            if iv is not None:
                ivs.append(iv)

        if ivs:
            self.iv_history.append(self.median(ivs))
        if self.iv_history:
            return max(0.12, min(0.65, self.median(list(self.iv_history))))
        return self.SIGMA

    def best_bid_ask(self, order_depth: OrderDepth):
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders.keys())
        best_ask = min(order_depth.sell_orders.keys())
        bid_volume = abs(order_depth.buy_orders[best_bid])
        ask_volume = abs(order_depth.sell_orders[best_ask])
        return best_bid, best_ask, bid_volume, ask_volume

    def remaining_buy(self, product: str, position: int) -> int:
        return self.POSITION_LIMITS[product] - position

    def remaining_sell(self, product: str, position: int) -> int:
        return self.POSITION_LIMITS[product] + position

    def option_cap(self, strike: float) -> int:
        if strike >= 6000:
            return self.MAX_FAR_OTM_POS
        return self.MAX_OPTION_POS

    def tte_years(self, timestamp: int) -> float:
        # During the Round 3 day, TTE decays from 5d toward 4d.
        day_fraction = min(max(timestamp / self.DAY_TICKS, 0.0), 1.0)
        tte_days = max(0.05, self.ROUND3_TTE_DAYS - day_fraction)
        return tte_days / self.DAYS_PER_YEAR

    def predict_hydrogel_fair(
        self,
        mid_price: float,
        ask_price: int,
        bid_price: int,
        ask_volume: int,
        bid_volume: int,
        mid_chg_1: float,
        mid_chg_3: float,
        imb_chg_1: float,
    ) -> float:
        spread = ask_price - bid_price
        imbalance = bid_volume / (bid_volume + ask_volume + 1e-5)
        micro_price = (
            bid_price * ask_volume + ask_price * bid_volume
        ) / (bid_volume + ask_volume + 1e-5)
        price_diff = mid_price - micro_price

        # Compact version of the HYDROGEL model generated from the training scripts.
        base_delta = (
            -13.8095
            + (-0.0291 * spread)
            + (28.511 * imbalance)
            + (1.0759 * price_diff)
            + (-0.0381 * mid_chg_1)
            + (-0.0079 * mid_chg_3)
            + (0.3466 * imb_chg_1)
        )

        rf_delta = 0.0
        if imbalance <= 0.4881:
            if price_diff <= 1.3337:
                if price_diff <= 0.5762:
                    rf_delta += -3.3488
                elif price_diff <= 0.904:
                    rf_delta += -2.1231
                else:
                    rf_delta += -1.3489
            elif price_diff <= 1.9333:
                if price_diff <= 1.4591:
                    rf_delta += -0.5551
                else:
                    rf_delta += 0.2267
            else:
                rf_delta += 1.4268
        else:
            if price_diff <= -1.3165:
                if price_diff <= -1.7444:
                    rf_delta += -2.4661
                elif price_diff <= -1.595:
                    rf_delta += -0.1796
                else:
                    rf_delta += 0.4571
            elif price_diff <= -0.5586:
                rf_delta += 3.8754
            elif price_diff <= -1.045:
                rf_delta += 0.1398
            else:
                rf_delta += 1.6782

        predicted_delta = max(-3.0, min(3.0, base_delta + rf_delta / 3.0))
        return micro_price + predicted_delta

    def predict_velvet_fair(
        self,
        mid_price: float,
        ask_price: int,
        bid_price: int,
        ask_volume: int,
        bid_volume: int,
        mid_chg_1: float,
        mid_chg_3: float,
        imb_chg_1: float,
    ) -> float:
        spread = ask_price - bid_price
        imbalance = bid_volume / (bid_volume + ask_volume + 1e-5)
        micro_price = (
            bid_price * ask_volume + ask_price * bid_volume
        ) / (bid_volume + ask_volume + 1e-5)
        price_diff = mid_price - micro_price

        # Day0-1 trained, day2 checked linear microstructure model for VELVET spot.
        predicted_delta = (
            -3.7784
            + (-0.0349 * spread)
            + (7.8773 * imbalance)
            + (1.3688 * price_diff)
            + (-0.0256 * mid_chg_1)
            + (0.0011 * mid_chg_3)
            + (-0.0263 * imb_chg_1)
        )
        predicted_delta = max(-2.5, min(2.5, predicted_delta))
        return micro_price + predicted_delta

    def trade_hydrogel(self, state: TradingState) -> List[Order]:
        product = self.HYDROGEL_PRODUCT
        order_depth = state.order_depths.get(product)
        if order_depth is None:
            return []
        top = self.best_bid_ask(order_depth)
        if top is None:
            return []

        best_bid, best_ask, bid_volume, ask_volume = top
        mid = (best_bid + best_ask) / 2.0
        imbalance = bid_volume / (bid_volume + ask_volume + 1e-5)
        self.hydrogel_mids.append(mid)
        self.hydrogel_imbalance.append(imbalance)
        if len(self.hydrogel_mids) < 4:
            return []

        mid_chg_1 = self.hydrogel_mids[-1] - self.hydrogel_mids[-2]
        mid_chg_3 = self.hydrogel_mids[-1] - self.hydrogel_mids[-4]
        imb_chg_1 = self.hydrogel_imbalance[-1] - self.hydrogel_imbalance[-2]
        ml_fair = self.predict_hydrogel_fair(
            mid,
            best_ask,
            best_bid,
            ask_volume,
            bid_volume,
            mid_chg_1,
            mid_chg_3,
            imb_chg_1,
        )
        rolling_fair = sum(self.hydrogel_mids) / len(self.hydrogel_mids)
        fair = self.HYDROGEL_ML_WEIGHT * ml_fair + (1 - self.HYDROGEL_ML_WEIGHT) * rolling_fair
        spread = best_ask - best_bid
        threshold = max(3.5, 0.30 * spread)
        position = state.position.get(product, 0)
        orders: List[Order] = []

        if (
            best_ask < fair - threshold
            and position < self.HYDROGEL_INTERNAL_CAP
            and mid_chg_3 > -self.HYDROGEL_TREND_GUARD
        ):
            qty = min(
                self.HYDROGEL_CLIP,
                ask_volume,
                self.HYDROGEL_INTERNAL_CAP - position,
                self.remaining_buy(product, position),
            )
            if qty > 0:
                orders.append(Order(product, best_ask, qty))
        elif (
            best_bid > fair + threshold
            and position > -self.HYDROGEL_INTERNAL_CAP
            and mid_chg_3 < self.HYDROGEL_TREND_GUARD
        ):
            qty = min(
                self.HYDROGEL_CLIP,
                bid_volume,
                self.HYDROGEL_INTERNAL_CAP + position,
                self.remaining_sell(product, position),
            )
            if qty > 0:
                orders.append(Order(product, best_bid, -qty))
        else:
            quote_edge = fair - mid
            if quote_edge > 1.2 and position < self.HYDROGEL_INTERNAL_CAP:
                price = min(best_bid + 1, best_ask - 1)
                qty = min(
                    self.HYDROGEL_CLIP,
                    self.HYDROGEL_INTERNAL_CAP - position,
                    self.remaining_buy(product, position),
                )
                if qty > 0 and price < best_ask:
                    orders.append(Order(product, price, qty))
            elif quote_edge < -1.2 and position > -self.HYDROGEL_INTERNAL_CAP:
                price = max(best_ask - 1, best_bid + 1)
                qty = min(
                    self.HYDROGEL_CLIP,
                    self.HYDROGEL_INTERNAL_CAP + position,
                    self.remaining_sell(product, position),
                )
                if qty > 0 and price > best_bid:
                    orders.append(Order(product, price, -qty))

        return orders

    def spot_signal_target(self, state: TradingState, spot_top) -> Tuple[int, float]:
        product = self.SPOT_PRODUCT
        best_bid, best_ask, bid_volume, ask_volume = spot_top
        mid = (best_bid + best_ask) / 2.0
        imbalance = bid_volume / (bid_volume + ask_volume + 1e-5)
        self.spot_mids.append(mid)
        self.spot_imbalance.append(imbalance)

        if len(self.spot_mids) < 4:
            return 0, mid

        mid_chg_1 = self.spot_mids[-1] - self.spot_mids[-2]
        mid_chg_3 = self.spot_mids[-1] - self.spot_mids[-4]
        imb_chg_1 = self.spot_imbalance[-1] - self.spot_imbalance[-2]
        fair = self.predict_velvet_fair(
            mid,
            best_ask,
            best_bid,
            ask_volume,
            bid_volume,
            mid_chg_1,
            mid_chg_3,
            imb_chg_1,
        )

        edge = fair - mid
        if edge > 1.8 and mid_chg_3 > -5.0:
            return self.SPOT_INTERNAL_CAP, fair
        if edge < -1.8 and mid_chg_3 < 5.0:
            return -self.SPOT_INTERNAL_CAP, fair
        if edge > 0.8:
            return self.SPOT_INTERNAL_CAP // 2, fair
        if edge < -0.8:
            return -self.SPOT_INTERNAL_CAP // 2, fair
        return 0, fair

    def trade_options(
        self,
        state: TradingState,
        spot_mid: float,
        t_years: float,
    ) -> Tuple[Dict[str, List[Order]], float]:
        option_infos = []
        current_option_delta = 0.0

        sigma = self.calibrated_sigma(state, spot_mid, t_years)

        for product, order_depth in state.order_depths.items():
            if not product.startswith(self.OPTION_PREFIX):
                continue
            top = self.best_bid_ask(order_depth)
            if top is None:
                continue

            strike = float(product.replace(self.OPTION_PREFIX, ""))
            best_bid, best_ask, bid_volume, ask_volume = top
            mid_price = (best_bid + best_ask) / 2.0
            spread = best_ask - best_bid
            fair, delta = self.calc_bs_call(spot_mid, strike, t_years, sigma)
            position = state.position.get(product, 0)
            current_option_delta += position * delta

            edge_buy = fair - best_ask
            edge_sell = best_bid - fair
            threshold = max(2.0, 0.75 * spread, 0.025 * max(mid_price, 1.0))

            if edge_buy > threshold:
                score = edge_buy / threshold
                option_infos.append(
                    (score, "BUY", product, best_ask, ask_volume, position, delta, strike)
                )
            if edge_sell > threshold:
                score = edge_sell / threshold
                option_infos.append(
                    (score, "SELL", product, best_bid, bid_volume, position, delta, strike)
                )

        result: Dict[str, List[Order]] = {}
        projected_delta = current_option_delta

        for _, side, product, price, book_volume, position, delta, strike in sorted(
            option_infos, reverse=True
        ):
            cap = self.option_cap(strike)
            if side == "BUY":
                qty = min(
                    self.OPTION_CLIP,
                    book_volume,
                    cap - position,
                    self.remaining_buy(product, position),
                )
                if qty <= 0:
                    continue
                new_delta = projected_delta + qty * delta
                if (
                    abs(new_delta) > self.MAX_ABS_OPTION_DELTA
                    and abs(new_delta) >= abs(projected_delta)
                ):
                    continue
                result.setdefault(product, []).append(Order(product, price, qty))
                projected_delta = new_delta
            else:
                qty = min(
                    self.OPTION_CLIP,
                    book_volume,
                    cap + position,
                    self.remaining_sell(product, position),
                )
                if qty <= 0:
                    continue
                new_delta = projected_delta - qty * delta
                if (
                    abs(new_delta) > self.MAX_ABS_OPTION_DELTA
                    and abs(new_delta) >= abs(projected_delta)
                ):
                    continue
                result.setdefault(product, []).append(Order(product, price, -qty))
                projected_delta = new_delta

        return result, projected_delta

    def trade_spot(
        self,
        state: TradingState,
        option_delta: float,
        spot_top,
    ) -> List[Order]:
        product = self.SPOT_PRODUCT
        current_spot_pos = state.position.get(product, 0)
        limit = self.POSITION_LIMITS[product]
        signal_target, fair = self.spot_signal_target(state, spot_top)
        hedge_target = int(round(-option_delta))
        target_spot_pos = signal_target + hedge_target
        target_spot_pos = max(-limit, min(limit, target_spot_pos))
        desired_change = target_spot_pos - current_spot_pos

        if abs(desired_change) <= self.SPOT_HEDGE_DEADBAND or spot_top is None:
            return []

        best_bid, best_ask, bid_volume, ask_volume = spot_top
        mid = (best_bid + best_ask) / 2.0
        spread = best_ask - best_bid
        orders: List[Order] = []
        if desired_change > 0:
            qty = min(
                desired_change,
                self.SPOT_HEDGE_CLIP,
                ask_volume,
                self.remaining_buy(product, current_spot_pos),
            )
            if qty > 0:
                if fair > best_ask + max(1.0, 0.25 * spread):
                    price = best_ask
                elif fair > mid + 0.8:
                    price = min(best_bid + 1, best_ask - 1)
                else:
                    price = best_bid
                orders.append(Order(product, int(price), qty))
        else:
            qty = min(
                -desired_change,
                self.SPOT_HEDGE_CLIP,
                bid_volume,
                self.remaining_sell(product, current_spot_pos),
            )
            if qty > 0:
                if fair < best_bid - max(1.0, 0.25 * spread):
                    price = best_bid
                elif fair < mid - 0.8:
                    price = max(best_ask - 1, best_bid + 1)
                else:
                    price = best_ask
                orders.append(Order(product, int(price), -qty))
        return orders

    def run(self, state: TradingState):
        result = {}

        hydrogel_result, _, _ = self.hydrogel_engine.run(state)
        hydrogel_orders = hydrogel_result.get(self.HYDROGEL_PRODUCT, [])
        if hydrogel_orders:
            result[self.HYDROGEL_PRODUCT] = hydrogel_orders

        if self.SPOT_PRODUCT not in state.order_depths:
            return result, 0, "No Spot Data"

        spot_depth = state.order_depths[self.SPOT_PRODUCT]
        spot_top = self.best_bid_ask(spot_depth)
        if spot_top is None:
            return result, 0, "Spot Empty"

        spot_bid, spot_ask, _, _ = spot_top
        spot_mid = (spot_ask + spot_bid) / 2.0

        t_years = self.tte_years(state.timestamp)
        option_orders, projected_option_delta = self.trade_options(state, spot_mid, t_years)
        result.update(option_orders)

        spot_orders = self.trade_spot(state, projected_option_delta, spot_top)
        if spot_orders:
            result[self.SPOT_PRODUCT] = spot_orders

        net_delta = projected_option_delta + state.position.get(self.SPOT_PRODUCT, 0)
        return result, 0, f"TTEd={t_years * self.DAYS_PER_YEAR:.2f} NetDelta={net_delta:.1f}"