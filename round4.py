import math
from collections import deque
from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List, Optional, Tuple
class Trader:
    HYDROGEL_PRODUCT = "HYDROGEL_PACK"
    SPOT_PRODUCT = "VELVETFRUIT_EXTRACT"
    OPTION_PREFIX = "VEV_"
    OWN_USER_ID = "SUBMISSION"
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
    ROUND4_TTE_DAYS = 4.0
    TTE_DAYS_OVERRIDE = None
    TTE_AUTO_DETECT = True
    TTE_CANDIDATE_START_DAYS = (4.0, 3.0, 2.0)
    TTE_IV_TARGET_BY_START_DAY = {
        4.0: 0.270,
        3.0: 0.287,
        2.0: 0.320,
    }
    DAY_TICKS = 1000000.0
    DAYS_PER_YEAR = 252.0
    SIGMA = 0.30
    MODEL_SIGMA_FLOOR = 0.24
    MODEL_SIGMA_CAP = 0.31
    IV_SMOOTHING_WINDOW = 20
    IV_LOWER = 0.03
    IV_UPPER = 1.50
    MIN_IV_OPTION_PRICE = 2.0
    DELTA_DEADBAND = 4.0
    DELTA_SOFT_BAND = 12.0
    HEDGE_FORCE_THRESHOLD = 28.0
    MAX_FULL_NET_DELTA_FORCE = 64.0
    MAX_HEDGE_STEP = 32
    OPTION_CLIP = 8
    OPTION_COVER_CLIP = 8
    SPOT_HEDGE_CLIP = 32
    SPOT_HEDGE_CROSS_FULL_NET_DELTA = 78.0
    SPOT_HEDGE_CROSS_FAIR_EDGE = 0.25
    MAX_OPTION_POS = 96
    MAX_FAR_OTM_POS = 14
    MAX_ABS_OPTION_DELTA = 125.0
    ADD_OPTION_DELTA_GUARD = 105.0
    MAX_FULL_NET_DELTA_AFTER_OPTION = 60.0
    OPTION_HEDGE_REENTRY_MIN_FULL_DELTA = 8.0
    OPTION_HEDGE_REENTRY_CLIP = {
        "VEV_5200": 8,
        "VEV_5300": 12,
    }
    OPTION_ENTRY_COOLDOWN = 500
    MAX_OPTION_ORDERS_PER_TICK = 3
    OPTION_COVER_PROFIT = {
        "VEV_5200": 26.0,
        "VEV_5300": 16.0,
    }
    OPTION_POST_COVER_PROFIT = {
        "VEV_5200": 6.0,
        "VEV_5300": 4.0,
    }
    OPTION_REENTRY_BUFFER_AFTER_COVER = {
        "VEV_5200": 5.0,
        "VEV_5300": 3.0,
    }
    OPTION_PLATFORM_IDLE_TICKS = 18000
    OPTION_PLATFORM_REENTRY_BUFFER_RELIEF = {
        "VEV_5300": 1.0,
    }
    OPTION_PLATFORM_REENTRY_SCORE_BONUS = {
        "VEV_5300": 0.25,
    }
    OPTION_REENTRY_SPOT_GUARD = {
        "VEV_5200": 1.80,
        "VEV_5300": 2.75,
    }
    OPTION_POST_COVER_REENTRY_CAP = {
        "VEV_5200": 88,
        "VEV_5300": 96,
    }
    OFE={"VEV_5200":112.0,"VEV_5300":53.0}
    OPTION_POST_COVER_REENTRY_DELAY = 2500
    MIN_OPTION_EDGE = 1.5
    PASSIVE_OPTION_EDGE = 2.0
    OPTION_TAKER_EDGE = 1.60
    OPTION_TAKER_BUY_EDGE = OPTION_TAKER_EDGE
    OPTION_TAKER_SELL_EDGE = OPTION_TAKER_EDGE
    OPTION_INVENTORY_SKEW = 0.08
    EDGE_SPREAD_MULT = 0.35
    EDGE_PCT_MULT = 0.008
    MAX_OPTION_SPREAD_PCT = 0.55
    MIN_TRADE_SCORE = 1.00
    SPOT_TREND_GUARD = 1.20
    HEDGE_LIQUIDITY_FRACTION = 0.75
    OPTION_HEDGE_RATIO = 0.20
    OPTION_TAIL_HEDGE_RATIO = 0.35
    OPTION_SPOT_EDGE_MULT = 1.00
    OPTION_SPOT_EDGE_CAP = 7.0
    OPTION_OPEN_SPOT_GUARD = 0.80
    OPTION_COUNTERPARTY_OPEN_GUARD = 2.00
    OPTION_EXTRA_EDGE_WITHOUT_DIRECTION = 2.50
    ENABLE_PASSIVE_OPTIONS = False
    COUNTERPARTY_SIGNAL_DECAY_TICKS = 2500.0
    COUNTERPARTY_OPTION_SIGNAL_CAP = 1.0
    COUNTERPARTY_SPOT_SIGNAL_CAP = 3.0
    COUNTERPARTY_TOXICITY_SCORE = {
        "Mark 14": 6.53,
        "Mark 67": 1.45,
        "Mark 01": 1.31,
        "Mark 22": -0.50,
        "Mark 49": -1.37,
        "Mark 55": -2.45,
        "Mark 38": -8.61,
    }
    TOXICITY_SPOT_ALPHA_SCALE = 0.22
    TOXICITY_OPTION_ALPHA_SCALE = 0.08
    TOXICITY_SIGNAL_CAP = 3.0
    TOXICITY_OPTION_TO_SPOT_LEAK = 0.20
    TOXICITY_SPOT_TO_OPTION_LEAK = 0.35
    TOXICITY_SOFT_GUARD = 1.10
    TOXICITY_HARD_GUARD = 2.35
    TOXICITY_MAKER_HARD_GUARD = 1.80
    TOXICITY_EDGE_PENALTY_MULT = 0.45
    OPTION_COUNTERPARTY_ALPHA = {
        "Mark 14": 0.35,
        "Mark 38": -0.40,
        "Mark 01": 0.05,
        "Mark 22": -0.03,
    }
    SPOT_COUNTERPARTY_ALPHA = {
        "Mark 14": 0.80,
        "Mark 01": 0.80,
        "Mark 67": 0.55,
        "Mark 22": -0.20,
        "Mark 49": -0.60,
        "Mark 55": -0.75,
        "Mark 38": -1.80,
    }
    ENABLE_OPTIONS = True
    ENABLE_PASSIVE_SPOT_MAKER = True
    ENABLE_DELTA_AWARE_SPOT_MAKER = True
    SELL_ONLY_OPTIONS = True
    OPTION_ALLOWED_PRODUCTS = {
        "VEV_5200",
        "VEV_5300",
    }
    SPOT_MAKER_EDGE = 1.3
    SPOT_MAKER_CLIP = 6
    SPOT_MAKER_POS_LIMIT = 36
    SPOT_MAKER_INVENTORY_SKEW = 0.10
    SPOT_MAKER_MIN_SPREAD = 2
    SPOT_MAKER_MOM_GUARD = 1.5
    SPOT_MAKER_OBI_GUARD = 0.35
    SPOT_MAKER_SPREAD_EDGE_MULT = 0.25
    SPOT_MAKER_ADVERSE_MOM_EDGE = 0.35
    SPOT_MAKER_PRICE_IMPROVE = 1
    SPOT_MAKER_TARGET_PRICE_IMPROVE = 1
    SPOT_MAKER_TARGET_CROSS_MID_GAP = 18
    SPOT_MAKER_TARGET_QUOTE_MIN_EDGE = 0.25
    SPOT_MAKER_DELTA_POS_LIMIT = 44
    SPOT_MAKER_DELTA_CLIP = 5
    SPOT_MAKER_FLAT_UNWIND_POS_LIMIT = 20
    SPOT_MAKER_FLAT_UNWIND_CLIP = 6
    SPOT_MAKER_TARGET_SIDE_DEADBAND = 6
    SPOT_MAKER_TARGET_EDGE_RELIEF = 0.60
    SPOT_MAKER_TARGET_EDGE_RELIEF_PER_UNIT = 0.04
    ENABLE_HYDROGEL = True
    HYDROGEL_LIMIT = 200
    HYDROGEL_MAX_HIST = 260
    HYDROGEL_WARMUP_OBS = 35
    HYDROGEL_FAST_WIN = 20
    HYDROGEL_MID_WIN = 50
    HYDROGEL_SLOW_WIN = 80
    HYDROGEL_LONG_WIN = 200
    HYDROGEL_SIGNAL_TH = 0.705
    HYDROGEL_EXIT_TH = 0.56
    HYDROGEL_MAX_TARGET = 42
    HYDROGEL_MAX_STEP = 12
    HYDROGEL_CLIP = 12
    HYDROGEL_EXIT_CLIP = 14
    HYDROGEL_MIN_SPREAD = 2
    HYDROGEL_MAX_SPREAD = 18
    HYDROGEL_PRICE_IMPROVE = 1
    HYDROGEL_STRONG_PRICE_IMPROVE = 2
    HYDROGEL_STRONG_QUOTE_TH = 0.76
    HYDROGEL_FILL_RECOVERY_OBS = 60
    HYDROGEL_LARGE_POS = 34
    HYDROGEL_MARK_FLOW_DECAY_TICKS = 2600.0
    HYDROGEL_MARK_FLOW_CAP = 4.0
    HYDROGEL_MARK_FLOW_SCALE = 0.20

    # Empirical dOption/dSpot slopes from processed_data/options_features_master.csv.
    # The final Round 4 day starts near TTE=4d, then decays toward TTE=3d.
    EMPIRICAL_DELTA_BY_TTE = {
        4.0: {
            "VEV_5200": 0.5951,
            "VEV_5300": 0.3766,
        },
        3.0: {
            "VEV_5200": 0.6138,
            "VEV_5300": 0.3784,
        },
        2.0: {
            "VEV_5200": 0.5910,
            "VEV_5300": 0.3302,
        },
    }
    def __init__(self):
        self.spot_mids = deque(maxlen=200)
        self.spot_imbalance = deque(maxlen=20)
        self.iv_history_by_product = {}
        self.market_iv_history = deque(maxlen=self.IV_SMOOTHING_WINDOW)
        self.last_option_entry_ts = {}
        self.counterparty_signal_by_product = {}
        self.toxicity_signal_by_product = {}
        self.last_counterparty_signal_ts = None
        self.detected_tte_start_days = None
        self.short_entry_value_by_product = {}
        self.short_entry_qty_by_product = {}
        self.last_cover_price_by_product = {}
        self.last_cover_ts_by_product = {}
        self.restored_state_ts = None
        self.hrf = None
        self.hydrogel_mids = deque(maxlen=self.HYDROGEL_MAX_HIST)
        self.hydrogel_spreads = deque(maxlen=self.HYDROGEL_MAX_HIST)
        self.hydrogel_obi = deque(maxlen=self.HYDROGEL_MAX_HIST)
        self.hydrogel_micro_dev = deque(maxlen=self.HYDROGEL_MAX_HIST)
        self.hydrogel_obs = 0
        self.hydrogel_mark_flow = 0.0
        self.hydrogel_last_mark_flow_ts = None
        self.hydrogel_last_trade_obs = -10**9
        self.hydrogel_last_fill_obs = -10**9
        self.hydrogel_prev_position = 0
    def clamp(self, x: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, x))
    def norm_cdf(self, x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    def median(self, vs: List[float]) -> float:
        ordered = sorted(vs)
        n = len(ordered)
        if n == 0:
            return self.SIGMA
        mid = n // 2
        if n % 2:
            return ordered[mid]
        return (ordered[mid - 1] + ordered[mid]) / 2.0
    def calc_bs_call(self, S: float, K: float, T: float, sigma: float):
        if T <= 0 or S <= 0 or K <= 0:
            return max(0.0, S - K), (1.0 if S > K else 0.0)
        vol_sqrt_t = sigma * math.sqrt(T)
        if vol_sqrt_t <= 0:
            return max(0.0, S - K), (1.0 if S > K else 0.0)
        d1 = (math.log(S / K) + 0.5 * sigma * sigma * T) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        fair = S * self.norm_cdf(d1) - K * self.norm_cdf(d2)
        delta = self.norm_cdf(d1)
        return fair, delta
    def smoothed_iv(self, product: str) -> Optional[float]:
        history = self.iv_history_by_product.get(product)
        if not history:
            return None
        return self.clamp(self.median(list(history)), self.IV_LOWER, self.IV_UPPER)
    def implied_vol_from_order_book(
        self,
        product: str,
        order_depth: OrderDepth,
        spot_mid: float,
        t_years: float,
        strike: Optional[float] = None,
    ) -> Optional[float]:
        if strike is None:
            if not product.startswith(self.OPTION_PREFIX):
                return None
            strike = float(product.replace(self.OPTION_PREFIX, ""))
        if (
            spot_mid <= 0
            or strike <= 0
            or t_years <= 0
            or not order_depth.buy_orders
            or not order_depth.sell_orders
        ):
            return self.smoothed_iv(product)
        best_bid = max(order_depth.buy_orders.keys())
        best_ask = min(order_depth.sell_orders.keys())
        if best_ask < best_bid:
            return self.smoothed_iv(product)
        bid_volume = abs(order_depth.buy_orders[best_bid])
        ask_volume = abs(order_depth.sell_orders[best_ask])
        mid_price = (best_bid + best_ask) / 2.0
        if bid_volume + ask_volume > 0:
            micro_price = (
                best_bid * ask_volume + best_ask * bid_volume
            ) / (bid_volume + ask_volume)
            option_price = 0.70 * mid_price + 0.30 * micro_price
        else:
            option_price = mid_price
        intrinsic = max(0.0, spot_mid - strike)
        spread = best_ask - best_bid
        spread_pct = spread / max(option_price, 1.0)
        if option_price < self.MIN_IV_OPTION_PRICE:
            return self.smoothed_iv(product)
        if option_price <= intrinsic + 0.25:
            return self.smoothed_iv(product)
        if spread_pct > 0.45:
            return self.smoothed_iv(product)
        low, high = self.IV_LOWER, self.IV_UPPER
        low_fair, _ = self.calc_bs_call(spot_mid, strike, t_years, low)
        high_fair, _ = self.calc_bs_call(spot_mid, strike, t_years, high)
        if option_price <= low_fair:
            iv = low
        elif option_price >= high_fair:
            iv = high
        else:
            for _ in range(28):
                mid = (low + high) / 2.0
                fair, _ = self.calc_bs_call(spot_mid, strike, t_years, mid)
                if fair < option_price:
                    low = mid
                else:
                    high = mid
            iv = (low + high) / 2.0
        history = self.iv_history_by_product.setdefault(
            product, deque(maxlen=self.IV_SMOOTHING_WINDOW)
        )
        history.append(self.clamp(iv, self.IV_LOWER, self.IV_UPPER))
        return self.smoothed_iv(product)
    def implied_vol_from_price(
        self,
        spot_mid: float,
        strike: float,
        t_years: float,
        option_price: float,
    ) -> Optional[float]:
        if (
            spot_mid <= 0
            or strike <= 0
            or t_years <= 0
            or option_price < self.MIN_IV_OPTION_PRICE
        ):
            return None
        intrinsic = max(0.0, spot_mid - strike)
        if option_price <= intrinsic + 0.25:
            return None
        low, high = self.IV_LOWER, self.IV_UPPER
        low_fair, _ = self.calc_bs_call(spot_mid, strike, t_years, low)
        high_fair, _ = self.calc_bs_call(spot_mid, strike, t_years, high)
        if option_price <= low_fair:
            return low
        if option_price >= high_fair:
            return high
        for _ in range(28):
            mid = (low + high) / 2.0
            fair, _ = self.calc_bs_call(spot_mid, strike, t_years, mid)
            if fair < option_price:
                low = mid
            else:
                high = mid
        return (low + high) / 2.0
    def effective_tte_years(
        self,
        state: TradingState,
        spot_mid: float,
        nominal_t_years: float,
        books: Optional[Dict[str, OrderDepth]] = None,
    ) -> float:
        if self.TTE_DAYS_OVERRIDE is not None or not self.TTE_AUTO_DETECT:
            return nominal_t_years
        books = books if books is not None else self.route_order_books(state)
        day_fraction = self.clamp(state.timestamp / self.DAY_TICKS, 0.0, 1.0)
        if self.detected_tte_start_days is not None:
            return max(0.05, self.detected_tte_start_days - day_fraction) / self.DAYS_PER_YEAR
        best_score = None
        best_start_days = self.ROUND4_TTE_DAYS
        for start_days in self.TTE_CANDIDATE_START_DAYS:
            tte_days = max(0.05, start_days - day_fraction)
            t_years = tte_days / self.DAYS_PER_YEAR
            ivs = []
            for product, order_depth in books.items():
                if not product.startswith(self.OPTION_PREFIX):
                    continue
                info = self.option_book_info(order_depth)
                if info is None:
                    continue
                _, _, _, _, mid_price, _, spread_pct = info
                if spread_pct > 0.45:
                    continue
                strike = float(product.replace(self.OPTION_PREFIX, ""))
                moneyness = strike / max(spot_mid, 1.0)
                if moneyness < 0.95 or moneyness > 1.08:
                    continue
                iv = self.implied_vol_from_price(
                    spot_mid,
                    strike,
                    t_years,
                    mid_price,
                )
                if iv is not None:
                    ivs.append(iv)
            if len(ivs) < 3:
                continue
            median_iv = self.median(ivs)
            target_iv = self.TTE_IV_TARGET_BY_START_DAY.get(start_days, self.SIGMA)
            score = abs(median_iv - target_iv)
            if best_score is None or score < best_score:
                best_score = score
                best_start_days = start_days
        if best_score is None:
            return nominal_t_years
        self.detected_tte_start_days = best_start_days
        return max(0.05, best_start_days - day_fraction) / self.DAYS_PER_YEAR
    def option_book_info(self, order_depth: OrderDepth):
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders.keys())
        best_ask = min(order_depth.sell_orders.keys())
        if best_ask < best_bid:
            return None
        bid_volume = abs(order_depth.buy_orders[best_bid])
        ask_volume = abs(order_depth.sell_orders[best_ask])
        mid_price = (best_bid + best_ask) / 2.0
        spread = best_ask - best_bid
        spread_pct = spread / max(mid_price, 1.0)
        return best_bid, best_ask, bid_volume, ask_volume, mid_price, spread, spread_pct
    def calibrated_sigma(
        self,
        state: TradingState,
        spot_mid: float,
        t_years: float,
        books: Optional[Dict[str, OrderDepth]] = None,
    ) -> float:
        ivs = []
        books = books if books is not None else self.route_order_books(state)
        for product, order_depth in books.items():
            if not product.startswith(self.OPTION_PREFIX):
                continue
            info = self.option_book_info(order_depth)
            if info is None:
                continue
            _, _, _, _, mid_price, _, spread_pct = info
            strike = float(product.replace(self.OPTION_PREFIX, ""))
            moneyness = strike / max(spot_mid, 1.0)
            if mid_price < self.MIN_IV_OPTION_PRICE:
                continue
            if spread_pct > 0.35:
                continue
            if moneyness < 0.90 or moneyness > 1.12:
                continue
            iv = self.implied_vol_from_order_book(
                product, order_depth, spot_mid, t_years, strike
            )
            if iv is not None:
                ivs.append(iv)
        if ivs:
            sigma = self.clamp(self.median(ivs), self.IV_LOWER, self.IV_UPPER)
            sigma = self.clamp(sigma, self.MODEL_SIGMA_FLOOR, self.MODEL_SIGMA_CAP)
            self.market_iv_history.append(sigma)
            return sigma
        if self.market_iv_history:
            return self.clamp(
                self.median(list(self.market_iv_history)),
                self.MODEL_SIGMA_FLOOR,
                self.MODEL_SIGMA_CAP,
            )
        return self.SIGMA
    def damped_hedge_target(
        self,
        option_delta: float,
        current_spot_position: int,
        limit: int = 200,
        deadband: Optional[float] = None,
        soft_band: Optional[float] = None,
        max_step: Optional[int] = None,
    ) -> int:
        if deadband is None:
            deadband = self.DELTA_DEADBAND
        if soft_band is None:
            soft_band = self.DELTA_SOFT_BAND
        if max_step is None:
            max_step = self.MAX_HEDGE_STEP
        net_delta = option_delta + current_spot_position
        abs_net_delta = abs(net_delta)
        if abs_net_delta <= deadband:
            return int(current_spot_position)
        direction = 1.0 if net_delta > 0 else -1.0
        excess_delta = direction * (abs_net_delta - deadband)
        if abs_net_delta < soft_band:
            soften = (abs_net_delta - deadband) / max(soft_band - deadband, 1.0)
            excess_delta *= self.clamp(soften, 0.0, 1.0)
        desired_change = -excess_delta
        desired_change = self.clamp(desired_change, -max_step, max_step)
        target = current_spot_position + desired_change
        return int(round(self.clamp(target, -limit, limit)))
    def predict_velvet_delta(
        self,
        product: str,
        spot_mid: float,
        strike: Optional[float] = None,
        t_years: Optional[float] = None,
        option_mid: Optional[float] = None,
        spread: float = 0.0,
        bs_delta: Optional[float] = None,
        sigma: Optional[float] = None,
        order_depth: Optional[OrderDepth] = None,
    ) -> float:
        if strike is None:
            if not product.startswith(self.OPTION_PREFIX):
                return 0.0
            strike = float(product.replace(self.OPTION_PREFIX, ""))
        if spot_mid <= 0 or strike <= 0:
            return 0.0
        if t_years is None:
            t_years = self.ROUND4_TTE_DAYS / self.DAYS_PER_YEAR
        live_sigma = None
        if order_depth is not None:
            live_sigma = self.implied_vol_from_order_book(
                product, order_depth, spot_mid, t_years, strike
            )
        if sigma is None:
            sigma = live_sigma if live_sigma is not None else self.SIGMA
        if bs_delta is None:
            _, bs_delta = self.calc_bs_call(spot_mid, strike, t_years, sigma)
        bs_delta = self.clamp(bs_delta, 0.0, 1.0)
        tte_days = self.clamp(t_years * self.DAYS_PER_YEAR, 0.05, self.ROUND4_TTE_DAYS)
        available_ttes = sorted(self.EMPIRICAL_DELTA_BY_TTE.keys())
        lower_tte = available_ttes[0]
        upper_tte = available_ttes[-1]
        for tte in available_ttes:
            if tte <= tte_days:
                lower_tte = tte
            if tte >= tte_days:
                upper_tte = tte
                break
        lower_delta = self.EMPIRICAL_DELTA_BY_TTE[lower_tte].get(product)
        upper_delta = self.EMPIRICAL_DELTA_BY_TTE[upper_tte].get(product)
        if lower_delta is None or upper_delta is None:
            moneyness = spot_mid / strike
            empirical_delta = 1.0 / (1.0 + math.exp(-(moneyness - 1.0) / 0.018))
        elif lower_tte == upper_tte:
            empirical_delta = lower_delta
        else:
            weight = (tte_days - lower_tte) / (upper_tte - lower_tte)
            empirical_delta = lower_delta + weight * (upper_delta - lower_delta)
        empirical_delta = self.clamp(empirical_delta, 0.0, 1.0)
        moneyness_gap = abs(spot_mid / strike - 1.0)
        spread_pct = spread / max(option_mid or 1.0, 1.0)
        tail_weight = self.clamp(moneyness_gap / 0.08, 0.0, 1.0)
        wide_book_weight = self.clamp((spread_pct - 0.04) / 0.25, 0.0, 1.0)
        iv_confidence = 1.0 if live_sigma is not None else 0.0
        empirical_weight = self.clamp(
            0.60
            + 0.25 * tail_weight
            + 0.10 * wide_book_weight
            - 0.10 * iv_confidence * (1.0 - tail_weight),
            0.50,
            0.95,
        )
        corrected_delta = (
            empirical_weight * empirical_delta
            + (1.0 - empirical_weight) * bs_delta
        )
        if option_mid is not None and option_mid <= 1.5 and strike > spot_mid:
            corrected_delta = min(corrected_delta, 0.02)
        if strike >= 6000 and strike > spot_mid:
            corrected_delta = min(corrected_delta, 0.02)
        if strike <= 4500 and spot_mid > strike:
            corrected_delta = max(corrected_delta, 0.90)
        return self.clamp(corrected_delta, 0.0, 1.0)
    def corrected_option_delta(self, *args, **kwargs) -> float:
        return self.predict_velvet_delta(*args, **kwargs)
    def best_bid_ask(self, order_depth: OrderDepth):
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders.keys())
        best_ask = min(order_depth.sell_orders.keys())
        bid_volume = abs(order_depth.buy_orders[best_bid])
        ask_volume = abs(order_depth.sell_orders[best_ask])
        return best_bid, best_ask, bid_volume, ask_volume
    def route_order_books(self, state: TradingState) -> Dict[str, OrderDepth]:
        return getattr(state, "order_depths", None) or {}
    def routed_book_top(
        self,
        books: Dict[str, OrderDepth],
        product: str,
    ):
        order_depth = books.get(product)
        if order_depth is None:
            return None
        return self.best_bid_ask(order_depth)
    def tte_years(self, timestamp: int) -> float:
        day_fraction = self.clamp(timestamp / self.DAY_TICKS, 0.0, 1.0)
        start_tte_days = (
            self.TTE_DAYS_OVERRIDE
            if self.TTE_DAYS_OVERRIDE is not None
            else self.ROUND4_TTE_DAYS
        )
        tte_days = max(0.05, start_tte_days - day_fraction)
        return tte_days / self.DAYS_PER_YEAR
    def remaining_buy(self, product: str, position: int) -> int:
        return self.POSITION_LIMITS[product] - position
    def remaining_sell(self, product: str, position: int) -> int:
        return self.POSITION_LIMITS[product] + position
    def option_cap(self, strike: float) -> int:
        if strike >= 6000:
            return self.MAX_FAR_OTM_POS
        if strike >= 5500:
            return min(self.MAX_OPTION_POS, 20)
        if strike <= 5100:
            return min(self.MAX_OPTION_POS, 24)
        return self.MAX_OPTION_POS
    def sync_short_entry_state(self, product: str, position: int) -> None:
        if position >= 0:
            self.short_entry_value_by_product.pop(product, None)
            self.short_entry_qty_by_product.pop(product, None)
            return
        actual_short = -position
        tracked_qty = self.short_entry_qty_by_product.get(product, 0)
        if tracked_qty <= 0:
            last_cover = self.last_cover_price_by_product.get(product)
            buffer = self.option_reentry_buffer(product)
            post_profit = self.OPTION_POST_COVER_PROFIT.get(product)
            if last_cover is not None and buffer is not None and post_profit is not None:
                fallback_avg = float(last_cover + buffer + post_profit)
                self.short_entry_qty_by_product[product] = actual_short
                self.short_entry_value_by_product[product] = fallback_avg * actual_short
            return
        if tracked_qty > actual_short:
            avg_entry = self.short_entry_value_by_product.get(product, 0.0) / tracked_qty
            self.short_entry_qty_by_product[product] = actual_short
            self.short_entry_value_by_product[product] = avg_entry * actual_short
        elif tracked_qty < actual_short:
            avg_entry = self.short_entry_value_by_product.get(product, 0.0) / tracked_qty
            last_cover = self.last_cover_price_by_product.get(product)
            buffer = self.option_reentry_buffer(product)
            post_profit = self.OPTION_POST_COVER_PROFIT.get(product, 0.0)
            if last_cover is not None and buffer is not None:
                avg_entry = max(avg_entry, float(last_cover + buffer + post_profit))
            missing_qty = actual_short - tracked_qty
            self.short_entry_qty_by_product[product] = actual_short
            self.short_entry_value_by_product[product] = (
                self.short_entry_value_by_product.get(product, 0.0)
                + avg_entry * missing_qty
            )
    def record_short_entry(self, product: str, price: int, qty: int) -> None:
        if qty <= 0:
            return
        self.short_entry_value_by_product[product] = (
            self.short_entry_value_by_product.get(product, 0.0) + price * qty
        )
        self.short_entry_qty_by_product[product] = (
            self.short_entry_qty_by_product.get(product, 0) + qty
        )
    def record_short_cover(
        self,
        product: str,
        qty: int,
        price: Optional[int] = None,
        timestamp: Optional[int] = None,
    ) -> None:
        if qty <= 0:
            return
        if price is not None:
            self.last_cover_price_by_product[product] = float(price)
            if timestamp is not None:
                self.last_cover_ts_by_product[product] = int(timestamp)
        tracked_qty = self.short_entry_qty_by_product.get(product, 0)
        if tracked_qty <= 0:
            return
        avg_entry = self.short_entry_value_by_product.get(product, 0.0) / tracked_qty
        remaining = max(0, tracked_qty - qty)
        if remaining == 0:
            self.short_entry_qty_by_product.pop(product, None)
            self.short_entry_value_by_product.pop(product, None)
        else:
            self.short_entry_qty_by_product[product] = remaining
            self.short_entry_value_by_product[product] = avg_entry * remaining
    def short_avg_entry(self, product: str, position: int) -> Optional[float]:
        self.sync_short_entry_state(product, position)
        qty = self.short_entry_qty_by_product.get(product, 0)
        if position < 0 and qty <= 0:
            avg = self.OFE.get(product)
            if avg is not None:
                qty = -position
                self.short_entry_qty_by_product[product] = qty
                self.short_entry_value_by_product[product] = avg * qty
                return avg
        elif position < 0 and product not in self.last_cover_price_by_product:
            avg = self.OFE.get(product)
            if avg is not None and self.short_entry_value_by_product.get(product, 0.0) / max(1, qty) < avg:
                self.short_entry_value_by_product[product] = avg * qty
        if position >= 0 or qty <= 0:
            return None
        return self.short_entry_value_by_product.get(product, 0.0) / qty
    def restore_strategy_state(self, state: TradingState) -> None:
        timestamp = getattr(state, "timestamp", None)
        if self.restored_state_ts == timestamp:
            return
        self.restored_state_ts = timestamp
        data = getattr(state, "traderData", "") or ""
        if not isinstance(data, str) or not data.startswith("V|"):
            return
        try:
            for chunk in data[2:].split(";"):
                if not chunk:
                    continue
                suffix, qty, value, cover, cover_ts, entry_ts = chunk.split(":")
                product = self.OPTION_PREFIX + suffix
                qty_i = int(float(qty))
                if qty_i > 0:
                    self.short_entry_qty_by_product[product] = qty_i
                    self.short_entry_value_by_product[product] = float(value)
                cover_f = float(cover)
                if cover_f >= 0:
                    self.last_cover_price_by_product[product] = cover_f
                    self.last_cover_ts_by_product[product] = int(float(cover_ts))
                entry_i = int(float(entry_ts))
                if entry_i > -1:
                    self.last_option_entry_ts[product] = entry_i
        except Exception:
            return
    def pack_strategy_state(
        self,
        t_years: float,
        sigma: float,
        net_delta: float,
        toxic_flow: float,
    ) -> str:
        chunks = []
        for product in ("VEV_5200", "VEV_5300"):
            qty = int(self.short_entry_qty_by_product.get(product, 0))
            value = float(self.short_entry_value_by_product.get(product, 0.0))
            cover = self.last_cover_price_by_product.get(product, -1.0)
            cover_ts = self.last_cover_ts_by_product.get(product, -1)
            entry_ts = self.last_option_entry_ts.get(product, -1)
            chunks.append(
                f"{product[-4:]}:{qty}:{value:.1f}:{float(cover):.1f}:{int(cover_ts)}:{int(entry_ts)}"
            )
        return "V|" + ";".join(chunks)
    def option_reentry_after_cover_ok(
        self,
        product: str,
        sell_price: float,
        timestamp: Optional[int] = None,
    ) -> bool:
        last_cover_price = self.last_cover_price_by_product.get(product)
        buffer = self.option_reentry_buffer(product, timestamp)
        if last_cover_price is None or buffer is None:
            return True
        if timestamp is not None:
            last_cover_ts = self.last_cover_ts_by_product.get(product)
            if (
                last_cover_ts is not None
                and timestamp - last_cover_ts < self.OPTION_POST_COVER_REENTRY_DELAY
            ):
                return False
        return sell_price >= last_cover_price + buffer
    def option_reentry_buffer(
        self,
        product: str,
        timestamp: Optional[int] = None,
    ) -> Optional[float]:
        buffer = self.OPTION_REENTRY_BUFFER_AFTER_COVER.get(product)
        if buffer is None:
            return None
        if timestamp is None:
            return buffer
        last_cover_ts = self.last_cover_ts_by_product.get(product)
        if last_cover_ts is None:
            return buffer
        idle_ticks = timestamp - last_cover_ts
        if idle_ticks < self.OPTION_PLATFORM_IDLE_TICKS:
            return buffer
        relief = self.OPTION_PLATFORM_REENTRY_BUFFER_RELIEF.get(product, 0.0)
        return max(0.5, buffer - relief)
    def option_reentry_spot_guard(self, product: str) -> float:
        return self.OPTION_REENTRY_SPOT_GUARD.get(product, self.SPOT_TREND_GUARD)
    def option_platform_reentry_score_bonus(
        self,
        product: str,
        timestamp: int,
    ) -> float:
        last_cover_ts = self.last_cover_ts_by_product.get(product)
        if last_cover_ts is None:
            return 0.0
        if timestamp - last_cover_ts < self.OPTION_PLATFORM_IDLE_TICKS:
            return 0.0
        return self.OPTION_PLATFORM_REENTRY_SCORE_BONUS.get(product, 0.0)
    def option_sell_clip(self, product: str, full_net_delta: float) -> int:
        if (
            product in self.last_cover_price_by_product
            and full_net_delta > self.OPTION_HEDGE_REENTRY_MIN_FULL_DELTA
        ):
            return self.OPTION_HEDGE_REENTRY_CLIP.get(product, self.OPTION_CLIP)
        return self.OPTION_CLIP
    def post_cover_reentry_cap(
        self,
        product: str,
        default_cap: int,
        timestamp: Optional[int] = None,
    ) -> int:
        if product not in self.last_cover_price_by_product:
            return default_cap
        return min(default_cap, self.OPTION_POST_COVER_REENTRY_CAP.get(product, default_cap))
    def option_cover_profit_threshold(self, product: str) -> float:
        if product in self.last_cover_price_by_product:
            return self.OPTION_POST_COVER_PROFIT.get(
                product,
                self.OPTION_COVER_PROFIT.get(product, 10**9),
            )
        return self.OPTION_COVER_PROFIT.get(product, 10**9)
    def product_signal_cap(self, product: str) -> float:
        product = str(product)
        if product.startswith(self.OPTION_PREFIX):
            return self.COUNTERPARTY_OPTION_SIGNAL_CAP
        return self.COUNTERPARTY_SPOT_SIGNAL_CAP
    def product_toxicity_cap(self, product: str) -> float:
        return self.TOXICITY_SIGNAL_CAP
    def counterparty_toxicity_alpha(self, product: str, trader: Optional[str]) -> float:
        if trader is None:
            return 0.0
        score = self.COUNTERPARTY_TOXICITY_SCORE.get(trader)
        if score is None:
            return 0.0
        scale = (
            self.TOXICITY_OPTION_ALPHA_SCALE
            if str(product).startswith(self.OPTION_PREFIX)
            else self.TOXICITY_SPOT_ALPHA_SCALE
        )
        return score * scale
    def get_toxicity_signal(self, product: str) -> float:
        product = str(product)
        own_signal = self.toxicity_signal_by_product.get(product, 0.0)
        if product.startswith(self.OPTION_PREFIX):
            own_signal += (
                self.TOXICITY_SPOT_TO_OPTION_LEAK
                * self.toxicity_signal_by_product.get(self.SPOT_PRODUCT, 0.0)
            )
        return self.clamp(
            own_signal,
            -self.product_toxicity_cap(product),
            self.product_toxicity_cap(product),
        )
    def toxicity_adverse_score(self, product: str, side: str) -> float:
        flow = self.get_toxicity_signal(product)
        desired_exposure = 1.0 if side == "BUY" else -1.0
        return -desired_exposure * flow
    def toxicity_allows_trade(
        self,
        product: str,
        side: str,
        role: str = "OPEN",
        risk_reducing: bool = False,
    ) -> bool:
        if risk_reducing:
            return True
        adverse = self.toxicity_adverse_score(product, side)
        hard_guard = (
            self.TOXICITY_MAKER_HARD_GUARD
            if role == "MAKER"
            else self.TOXICITY_HARD_GUARD
        )
        return adverse <= hard_guard
    def toxicity_edge_penalty(
        self,
        product: str,
        side: str,
        role: str = "OPEN",
        risk_reducing: bool = False,
    ) -> float:
        if risk_reducing:
            return 0.0
        adverse = self.toxicity_adverse_score(product, side)
        soft_guard = (
            0.75 * self.TOXICITY_SOFT_GUARD
            if role == "MAKER"
            else self.TOXICITY_SOFT_GUARD
        )
        return self.TOXICITY_EDGE_PENALTY_MULT * max(0.0, adverse - soft_guard)
    def get_counterparty_signal(self, product: str, cap: Optional[float] = None) -> float:
        if cap is None:
            cap = self.product_signal_cap(product)
        return self.clamp(
            self.counterparty_signal_by_product.get(product, 0.0),
            -cap,
            cap,
        )
    def update_counterparty_signals(self, state: TradingState) -> None:
        timestamp = getattr(state, "timestamp", 0)
        if self.last_counterparty_signal_ts is not None:
            dt = max(0, timestamp - self.last_counterparty_signal_ts)
            if dt > 0:
                decay = math.exp(-dt / self.COUNTERPARTY_SIGNAL_DECAY_TICKS)
                for product in list(self.counterparty_signal_by_product.keys()):
                    value = self.counterparty_signal_by_product[product] * decay
                    if abs(value) < 0.05:
                        del self.counterparty_signal_by_product[product]
                    else:
                        self.counterparty_signal_by_product[product] = value
                for product in list(self.toxicity_signal_by_product.keys()):
                    value = self.toxicity_signal_by_product[product] * decay
                    if abs(value) < 0.05:
                        del self.toxicity_signal_by_product[product]
                    else:
                        self.toxicity_signal_by_product[product] = value
        self.last_counterparty_signal_ts = timestamp
        market_trades = getattr(state, "market_trades", None) or {}
        if isinstance(market_trades, dict):
            trade_iter = market_trades.items()
        else:
            trade_iter = []
        for product, trades in trade_iter:
            if (
                product not in (self.SPOT_PRODUCT, self.HYDROGEL_PRODUCT)
                and not str(product).startswith(self.OPTION_PREFIX)
            ):
                continue
            alpha_map = (
                self.OPTION_COUNTERPARTY_ALPHA
                if str(product).startswith(self.OPTION_PREFIX)
                else self.SPOT_COUNTERPARTY_ALPHA
            )
            cap = self.product_signal_cap(product)
            for trade in trades:
                qty = abs(getattr(trade, "quantity", 0) or 0)
                if qty <= 0:
                    continue
                size = math.sqrt(min(float(qty), 25.0))
                buyer = getattr(trade, "buyer", None)
                seller = getattr(trade, "seller", None)
                if buyer == self.OWN_USER_ID or seller == self.OWN_USER_ID:
                    continue
                impulse = 0.0
                toxicity_impulse = 0.0
                if buyer in alpha_map:
                    impulse += alpha_map[buyer] * size
                if seller in alpha_map:
                    impulse -= alpha_map[seller] * size
                toxicity_impulse += (
                    self.counterparty_toxicity_alpha(product, buyer) * size
                )
                toxicity_impulse -= (
                    self.counterparty_toxicity_alpha(product, seller) * size
                )
                if impulse == 0.0 and toxicity_impulse == 0.0:
                    continue
                if impulse != 0.0:
                    current = self.counterparty_signal_by_product.get(product, 0.0)
                    self.counterparty_signal_by_product[product] = self.clamp(
                        current + impulse,
                        -cap,
                        cap,
                    )
                if toxicity_impulse != 0.0:
                    toxic_current = self.toxicity_signal_by_product.get(product, 0.0)
                    toxicity_cap = self.product_toxicity_cap(product)
                    self.toxicity_signal_by_product[product] = self.clamp(
                        toxic_current + toxicity_impulse,
                        -toxicity_cap,
                        toxicity_cap,
                    )
                if str(product).startswith(self.OPTION_PREFIX):
                    if impulse != 0.0:
                        spot_current = self.counterparty_signal_by_product.get(
                            self.SPOT_PRODUCT,
                            0.0,
                        )
                        self.counterparty_signal_by_product[self.SPOT_PRODUCT] = self.clamp(
                            spot_current + 0.20 * impulse,
                            -self.COUNTERPARTY_SPOT_SIGNAL_CAP,
                            self.COUNTERPARTY_SPOT_SIGNAL_CAP,
                        )
                    if toxicity_impulse != 0.0:
                        spot_toxic_current = self.toxicity_signal_by_product.get(
                            self.SPOT_PRODUCT,
                            0.0,
                        )
                        self.toxicity_signal_by_product[self.SPOT_PRODUCT] = self.clamp(
                            spot_toxic_current
                            + self.TOXICITY_OPTION_TO_SPOT_LEAK * toxicity_impulse,
                            -self.TOXICITY_SIGNAL_CAP,
                            self.TOXICITY_SIGNAL_CAP,
                        )
    def counterparty_adjustment(
        self,
        state: TradingState,
        product: str,
        side: str,
    ) -> float:
        signal = self.get_counterparty_signal(product)
        return signal if side == "BUY" else -signal
    def adjusted_spot_fair(self, spot_top, update_history: bool) -> float:
        fair = self.spot_fair_from_top(spot_top, update_history=update_history)
        return fair + self.get_counterparty_signal(
            self.SPOT_PRODUCT,
            self.COUNTERPARTY_SPOT_SIGNAL_CAP,
        )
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
        predicted_move = (
            -3.7784
            + (-0.0349 * spread)
            + (7.8773 * imbalance)
            + (1.3688 * price_diff)
            + (-0.0256 * mid_chg_1)
            + (0.0011 * mid_chg_3)
            + (-0.0263 * imb_chg_1)
        )
        predicted_move = self.clamp(predicted_move, -2.5, 2.5)
        return micro_price + predicted_move
    def spot_signal_target(self, state: TradingState, spot_top) -> Tuple[int, float]:
        fair = self.adjusted_spot_fair(spot_top, update_history=True)
        return 0, fair
    def spot_fair_from_top(self, spot_top, update_history: bool) -> float:
        best_bid, best_ask, bid_volume, ask_volume = spot_top
        mid = (best_bid + best_ask) / 2.0
        imbalance = bid_volume / (bid_volume + ask_volume + 1e-5)
        if len(self.spot_mids) < 3:
            if update_history:
                self.spot_mids.append(mid)
                self.spot_imbalance.append(imbalance)
            return mid
        mid_chg_1 = mid - self.spot_mids[-1]
        mid_chg_3 = mid - self.spot_mids[-3]
        imb_chg_1 = imbalance - self.spot_imbalance[-1]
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
        if update_history:
            self.spot_mids.append(mid)
            self.spot_imbalance.append(imbalance)
        return fair
    def trade_velvet_spot_maker(
        self,
        state: TradingState,
        spot_top,
        target_position: int = 0,
        pos_limit: Optional[int] = None,
        clip: Optional[int] = None,
        update_history: bool = True,
        target_side_only: bool = False,
    ) -> List[Order]:
        product = self.SPOT_PRODUCT
        best_bid, best_ask, bid_volume, ask_volume = spot_top
        mid = (best_bid + best_ask) / 2.0
        spread = best_ask - best_bid
        position = state.position.get(product, 0)
        pos_limit = self.SPOT_MAKER_POS_LIMIT if pos_limit is None else pos_limit
        clip = self.SPOT_MAKER_CLIP if clip is None else clip
        orders: List[Order] = []
        fair = self.adjusted_spot_fair(spot_top, update_history=update_history)
        inventory_from_target = position - target_position
        fair_skewed = fair - self.SPOT_MAKER_INVENTORY_SKEW * inventory_from_target
        if spread < self.SPOT_MAKER_MIN_SPREAD:
            return orders
        recent_mom = 0.0
        if len(self.spot_mids) >= 4:
            recent_mom = self.spot_mids[-1] - self.spot_mids[-4]
        base_required_edge = max(
            self.SPOT_MAKER_EDGE,
            self.SPOT_MAKER_SPREAD_EDGE_MULT * spread,
        )
        buy_required_edge = base_required_edge + self.SPOT_MAKER_ADVERSE_MOM_EDGE * max(
            0.0, -recent_mom
        )
        sell_required_edge = base_required_edge + self.SPOT_MAKER_ADVERSE_MOM_EDGE * max(
            0.0, recent_mom
        )
        buy_edge = fair_skewed - best_bid
        sell_edge = best_ask - fair_skewed
        obi = (bid_volume - ask_volume) / (bid_volume + ask_volume + 1e-5)
        allow_buy = (
            recent_mom > -self.SPOT_MAKER_MOM_GUARD
            and obi > -self.SPOT_MAKER_OBI_GUARD
        )
        allow_sell = (
            recent_mom < self.SPOT_MAKER_MOM_GUARD
            and obi < self.SPOT_MAKER_OBI_GUARD
        )
        target_gap = target_position - position
        buy_risk_reducing = target_gap > 0
        sell_risk_reducing = target_gap < 0
        buy_required_edge += self.toxicity_edge_penalty(
            product,
            "BUY",
            role="MAKER",
            risk_reducing=buy_risk_reducing,
        )
        sell_required_edge += self.toxicity_edge_penalty(
            product,
            "SELL",
            role="MAKER",
            risk_reducing=sell_risk_reducing,
        )
        allow_buy = allow_buy and self.toxicity_allows_trade(
            product,
            "BUY",
            role="MAKER",
            risk_reducing=buy_risk_reducing,
        )
        allow_sell = allow_sell and self.toxicity_allows_trade(
            product,
            "SELL",
            role="MAKER",
            risk_reducing=sell_risk_reducing,
        )
        target_buy_active = False
        target_sell_active = False
        if target_side_only and abs(target_gap) > self.SPOT_MAKER_TARGET_SIDE_DEADBAND:
            edge_relief = min(
                self.SPOT_MAKER_TARGET_EDGE_RELIEF,
                self.SPOT_MAKER_TARGET_EDGE_RELIEF_PER_UNIT
                * (abs(target_gap) - self.SPOT_MAKER_TARGET_SIDE_DEADBAND),
            )
            if target_gap > 0:
                target_buy_active = True
                allow_sell = False
                buy_required_edge = max(0.5, buy_required_edge - edge_relief)
            else:
                target_sell_active = True
                allow_buy = False
                sell_required_edge = max(0.5, sell_required_edge - edge_relief)
        if (
            buy_edge >= buy_required_edge
            and allow_buy
            and position < target_position + pos_limit
        ):
            qty = min(
                clip,
                bid_volume,
                target_position + pos_limit - position,
                self.remaining_buy(product, position),
            )
            if qty > 0:
                price_improve = (
                    self.SPOT_MAKER_TARGET_PRICE_IMPROVE
                    if target_buy_active
                    else self.SPOT_MAKER_PRICE_IMPROVE
                )
                bid_price = max(
                    best_bid + price_improve,
                    int(math.floor(fair_skewed - buy_required_edge)),
                )
                bid_price = min(bid_price, best_ask - 1)
                if (
                    target_buy_active
                    and abs(target_gap) >= self.SPOT_MAKER_TARGET_CROSS_MID_GAP
                ):
                    bid_price = min(
                        bid_price,
                        int(math.floor(fair_skewed - self.SPOT_MAKER_TARGET_QUOTE_MIN_EDGE)),
                    )
                else:
                    bid_price = min(bid_price, int(math.floor(mid)))
                if bid_price > best_bid and bid_price < best_ask:
                    orders.append(Order(product, int(bid_price), int(qty)))
        if (
            sell_edge >= sell_required_edge
            and allow_sell
            and position > target_position - pos_limit
        ):
            qty = min(
                clip,
                ask_volume,
                position - (target_position - pos_limit),
                self.remaining_sell(product, position),
            )
            if qty > 0:
                price_improve = (
                    self.SPOT_MAKER_TARGET_PRICE_IMPROVE
                    if target_sell_active
                    else self.SPOT_MAKER_PRICE_IMPROVE
                )
                ask_price = min(
                    best_ask - price_improve,
                    int(math.ceil(fair_skewed + sell_required_edge)),
                )
                ask_price = max(ask_price, best_bid + 1)
                if (
                    target_sell_active
                    and abs(target_gap) >= self.SPOT_MAKER_TARGET_CROSS_MID_GAP
                ):
                    ask_price = max(
                        ask_price,
                        int(math.ceil(fair_skewed + self.SPOT_MAKER_TARGET_QUOTE_MIN_EDGE)),
                    )
                else:
                    ask_price = max(ask_price, int(math.ceil(mid)))
                if ask_price > best_bid and ask_price < best_ask:
                    orders.append(Order(product, int(ask_price), -int(qty)))
        return orders
    def trade_velvet_options(
        self,
        state: TradingState,
        spot_mid: float,
        t_years: float,
        spot_top,
        books: Dict[str, OrderDepth],
    ) -> Tuple[Dict[str, List[Order]], float]:
        model_sigma = self.calibrated_sigma(state, spot_mid, t_years, books)
        spot_bid, spot_ask, spot_bid_volume, spot_ask_volume = spot_top
        spot_fair = self.adjusted_spot_fair(spot_top, update_history=False)
        spot_edge = spot_fair - spot_mid
        pricing_spot_shift = self.clamp(
            self.OPTION_SPOT_EDGE_MULT * spot_edge,
            -self.OPTION_SPOT_EDGE_CAP,
            self.OPTION_SPOT_EDGE_CAP,
        )
        pricing_spot = max(1.0, spot_mid + pricing_spot_shift)
        current_option_delta = 0.0
        option_delta_by_product = {}
        candidates = []
        for product in self.POSITION_LIMITS:
            if not product.startswith(self.OPTION_PREFIX):
                continue
            if self.OPTION_ALLOWED_PRODUCTS and product not in self.OPTION_ALLOWED_PRODUCTS:
                continue
            strike = float(product.replace(self.OPTION_PREFIX, ""))
            order_depth = books.get(product)
            position = state.position.get(product, 0)
            info = self.option_book_info(order_depth) if order_depth is not None else None
            if info is None:
                delta = self.predict_velvet_delta(
                    product,
                    spot_mid,
                    strike=strike,
                    t_years=t_years,
                    sigma=model_sigma,
                )
                current_option_delta += position * delta
                option_delta_by_product[product] = delta
                continue
            best_bid, best_ask, bid_volume, ask_volume, mid_price, spread, spread_pct = info
            fair, _ = self.calc_bs_call(pricing_spot, strike, t_years, model_sigma)
            option_signal = self.get_counterparty_signal(
                product,
                self.COUNTERPARTY_OPTION_SIGNAL_CAP,
            )
            fair += option_signal
            fair_skewed = fair - self.OPTION_INVENTORY_SKEW * position
            delta = self.predict_velvet_delta(
                product,
                spot_mid,
                strike=strike,
                t_years=t_years,
                option_mid=mid_price,
                spread=spread,
                order_depth=order_depth,
            )
            current_option_delta += position * delta
            option_delta_by_product[product] = delta
            if spread_pct > self.MAX_OPTION_SPREAD_PCT:
                continue
            if mid_price <= 1.5 and strike > spot_mid:
                continue
            threshold = max(
                self.MIN_OPTION_EDGE,
                self.EDGE_SPREAD_MULT * spread,
                self.EDGE_PCT_MULT * max(mid_price, 1.0),
            )
            passive_edge = max(self.PASSIVE_OPTION_EDGE, threshold)
            taker_threshold = max(self.OPTION_TAKER_EDGE, threshold)
            max_buy_price = int(math.floor(fair_skewed - passive_edge))
            buy_price = min(best_ask - 1, max_buy_price)
            buy_edge = fair_skewed - buy_price
            min_sell_price = int(math.ceil(fair_skewed + passive_edge))
            sell_price = max(best_bid + 1, min(best_ask, min_sell_price))
            sell_edge = sell_price - fair_skewed
            max_buy_qty_by_spot = int(
                self.HEDGE_LIQUIDITY_FRACTION
                * spot_bid_volume
                / max(delta, 0.05)
            )
            max_sell_qty_by_spot = int(
                self.HEDGE_LIQUIDITY_FRACTION
                * spot_ask_volume
                / max(delta, 0.05)
            )
            cooldown_ok = (
                state.timestamp - self.last_option_entry_ts.get(product, -10**9)
                >= self.OPTION_ENTRY_COOLDOWN
            )
            buy_cooldown_ok = cooldown_ok or position < 0
            sell_cooldown_ok = cooldown_ok or position > 0
            short_avg_entry = self.short_avg_entry(product, position)
            cover_profit = (
                short_avg_entry - best_ask
                if short_avg_entry is not None and position < 0
                else None
            )
            cover_threshold = self.option_cover_profit_threshold(product)
            if (
                position < 0
                and cover_profit is not None
                and cover_profit >= cover_threshold
                and ask_volume > 0
            ):
                score = 10.0 + cover_profit / max(cover_threshold, 1.0)
                candidates.append(
                    (
                        score,
                        "BUY",
                        product,
                        best_ask,
                        min(ask_volume, -position),
                        position,
                        delta,
                        strike,
                    )
                )
            reentry_cap = self.post_cover_reentry_cap(
                product,
                self.option_cap(strike),
                state.timestamp,
            )
            reentry_room = reentry_cap + position
            last_cover_price = self.last_cover_price_by_product.get(product)
            reentry_buffer = self.option_reentry_buffer(product, state.timestamp)
            if (
                last_cover_price is not None
                and reentry_buffer is not None
                and reentry_room > 0
                and bid_volume > 0
                and max_sell_qty_by_spot > 0
                and sell_cooldown_ok
                and spot_edge < self.option_reentry_spot_guard(product)
                and self.toxicity_allows_trade(product, "SELL", role="OPEN")
                and self.option_reentry_after_cover_ok(
                    product, best_bid, state.timestamp
                )
            ):
                rebound_edge = best_bid - last_cover_price - reentry_buffer
                toxicity_penalty = self.toxicity_edge_penalty(
                    product,
                    "SELL",
                    role="OPEN",
                )
                score = (
                    1.05
                    + rebound_edge / max(reentry_buffer, 1.0)
                    + self.option_platform_reentry_score_bonus(
                        product,
                        state.timestamp,
                    )
                    - toxicity_penalty
                )
                candidates.append(
                    (
                        score,
                        "SELL",
                        product,
                        best_bid,
                        min(bid_volume, max_sell_qty_by_spot, reentry_room),
                        position,
                        delta,
                        strike,
                    )
                )
            taker_buy_edge = fair_skewed - best_ask
            taker_buy_threshold = max(self.OPTION_TAKER_BUY_EDGE, taker_threshold)
            buy_direction_ok = (
                position < 0
                or spot_edge > self.OPTION_OPEN_SPOT_GUARD
                or option_signal > self.OPTION_COUNTERPARTY_OPEN_GUARD
                or taker_buy_edge
                >= taker_buy_threshold + self.OPTION_EXTRA_EDGE_WITHOUT_DIRECTION
            )
            if (
                not self.SELL_ONLY_OPTIONS
                and best_ask > 0
                and taker_buy_edge >= taker_buy_threshold
                and buy_direction_ok
                and spot_edge > -self.SPOT_TREND_GUARD
                and max_buy_qty_by_spot > 0
                and ask_volume > 0
                and buy_cooldown_ok
                and self.toxicity_allows_trade(
                    product,
                    "BUY",
                    role="OPEN",
                    risk_reducing=position < 0,
                )
            ):
                toxicity_penalty = self.toxicity_edge_penalty(
                    product,
                    "BUY",
                    role="OPEN",
                    risk_reducing=position < 0,
                )
                score = (taker_buy_edge - toxicity_penalty) / taker_buy_threshold
                candidates.append(
                    (
                        score,
                        "BUY",
                        product,
                        best_ask,
                        min(ask_volume, max_buy_qty_by_spot),
                        position,
                        delta,
                        strike,
                    )
                )
            if (
                self.ENABLE_PASSIVE_OPTIONS
                and buy_price > 0
                and buy_price >= best_bid
                and buy_price < best_ask
                and buy_edge >= passive_edge
                and spot_edge > -self.SPOT_TREND_GUARD
                and max_buy_qty_by_spot > 0
                and (not self.SELL_ONLY_OPTIONS or position < 0)
                and buy_cooldown_ok
                and self.toxicity_allows_trade(
                    product,
                    "BUY",
                    role="OPEN",
                    risk_reducing=position < 0,
                )
            ):
                toxicity_penalty = self.toxicity_edge_penalty(
                    product,
                    "BUY",
                    role="OPEN",
                    risk_reducing=position < 0,
                )
                score = (buy_edge - toxicity_penalty) / passive_edge
                candidates.append(
                    (
                        score,
                        "BUY",
                        product,
                        buy_price,
                        max_buy_qty_by_spot,
                        position,
                        delta,
                        strike,
                    )
                )
            if (
                self.ENABLE_PASSIVE_OPTIONS
                and sell_price > best_bid
                and sell_edge >= passive_edge
                and spot_edge < self.SPOT_TREND_GUARD
                and max_sell_qty_by_spot > 0
                and self.option_reentry_after_cover_ok(
                    product, sell_price, state.timestamp
                )
                and sell_cooldown_ok
                and self.toxicity_allows_trade(product, "SELL", role="OPEN")
            ):
                toxicity_penalty = self.toxicity_edge_penalty(
                    product,
                    "SELL",
                    role="OPEN",
                )
                score = (sell_edge - toxicity_penalty) / passive_edge
                candidates.append(
                    (
                        score,
                        "SELL",
                        product,
                        sell_price,
                        max_sell_qty_by_spot,
                        position,
                        delta,
                        strike,
                    )
                )
            taker_sell_edge = best_bid - fair_skewed
            taker_sell_threshold = max(self.OPTION_TAKER_SELL_EDGE, taker_threshold)
            taker_sell_toxicity_penalty = self.toxicity_edge_penalty(
                product,
                "SELL",
                role="OPEN",
            )
            sell_direction_ok = (
                position > 0
                or spot_edge < -self.OPTION_OPEN_SPOT_GUARD
                or option_signal < -self.OPTION_COUNTERPARTY_OPEN_GUARD
                or taker_sell_edge
                >= (
                    taker_sell_threshold
                    + self.OPTION_EXTRA_EDGE_WITHOUT_DIRECTION
                    + taker_sell_toxicity_penalty
                )
            )
            if (
                best_bid > 0
                and taker_sell_edge >= taker_sell_threshold + taker_sell_toxicity_penalty
                and sell_direction_ok
                and spot_edge < self.SPOT_TREND_GUARD
                and max_sell_qty_by_spot > 0
                and self.toxicity_allows_trade(product, "SELL", role="OPEN")
                and self.option_reentry_after_cover_ok(
                    product, best_bid, state.timestamp
                )
                and bid_volume > 0
                and sell_cooldown_ok
            ):
                score = (
                    taker_sell_edge - taker_sell_toxicity_penalty
                ) / taker_sell_threshold
                candidates.append(
                    (
                        score,
                        "SELL",
                        product,
                        best_bid,
                        min(bid_volume, max_sell_qty_by_spot),
                        position,
                        delta,
                        strike,
                    )
                )
        result: Dict[str, List[Order]] = {}
        projected_option_delta = current_option_delta
        projected_positions = {
            product: state.position.get(product, 0)
            for product in self.POSITION_LIMITS
        }
        projected_spot_position = state.position.get(self.SPOT_PRODUCT, 0)
        option_orders_sent = 0
        for (
            score,
            side,
            product,
            price,
            book_volume,
            position,
            delta,
            strike,
        ) in sorted(candidates, reverse=True):
            if score < self.MIN_TRADE_SCORE:
                break
            cap = self.option_cap(strike)
            position = projected_positions.get(product, position)
            if side == "BUY":
                if self.SELL_ONLY_OPTIONS and position >= 0:
                    continue
                buy_clip = self.OPTION_COVER_CLIP if position < 0 else self.OPTION_CLIP
                qty = min(
                    buy_clip,
                    book_volume,
                    -position if self.SELL_ONLY_OPTIONS else cap - position,
                    self.remaining_buy(product, position),
                )
                if qty <= 0:
                    continue
                new_option_delta = projected_option_delta + qty * delta
                if (
                    abs(projected_option_delta) > self.ADD_OPTION_DELTA_GUARD
                    and abs(new_option_delta) > abs(projected_option_delta)
                ):
                    continue
                if (
                    abs(new_option_delta) > self.MAX_ABS_OPTION_DELTA
                    and abs(new_option_delta) >= abs(projected_option_delta)
                ):
                    continue
                result.setdefault(product, []).append(Order(product, int(price), int(qty)))
                projected_option_delta = new_option_delta
                projected_positions[product] = position + qty
                if position < 0:
                    self.record_short_cover(product, qty, int(price), state.timestamp)
                self.last_option_entry_ts[product] = state.timestamp
                option_orders_sent += 1
                if option_orders_sent >= self.MAX_OPTION_ORDERS_PER_TICK:
                    break
                continue
            if not self.option_reentry_after_cover_ok(product, price, state.timestamp):
                continue
            cap = self.post_cover_reentry_cap(product, cap, state.timestamp)
            current_full_net_delta = projected_option_delta + projected_spot_position
            sell_clip = self.option_sell_clip(product, current_full_net_delta)
            qty = min(
                sell_clip,
                book_volume,
                cap + position,
                self.remaining_sell(product, position),
            )
            if qty <= 0:
                continue
            new_option_delta = projected_option_delta - qty * delta
            if (
                abs(projected_option_delta) > self.ADD_OPTION_DELTA_GUARD
                and abs(new_option_delta) > abs(projected_option_delta)
            ):
                continue
            if (
                abs(new_option_delta) > self.MAX_ABS_OPTION_DELTA
                and abs(new_option_delta) >= abs(projected_option_delta)
            ):
                continue
            new_full_net_delta = new_option_delta + projected_spot_position
            if (
                abs(new_full_net_delta) > self.MAX_FULL_NET_DELTA_AFTER_OPTION
                and abs(new_full_net_delta) >= abs(current_full_net_delta)
            ):
                continue
            result.setdefault(product, []).append(Order(product, int(price), -int(qty)))
            self.last_option_entry_ts[product] = state.timestamp
            projected_option_delta = new_option_delta
            projected_positions[product] = position - qty
            self.record_short_entry(product, int(price), int(qty))
            option_orders_sent += 1
            if option_orders_sent >= self.MAX_OPTION_ORDERS_PER_TICK:
                break
        return result, projected_option_delta
    def trade_velvet_spot_hedge(
        self,
        state: TradingState,
        option_delta: float,
        spot_top,
        force_hedge: bool = False,
        allow_cross: bool = False,
    ) -> List[Order]:
        product = self.SPOT_PRODUCT
        current_spot_pos = state.position.get(product, 0)
        limit = self.POSITION_LIMITS[product]
        _, fair = self.spot_signal_target(state, spot_top)
        if force_hedge:
            raw_target = int(round(-option_delta))
            target_spot_pos = int(self.clamp(raw_target, -limit, limit))
            target_spot_pos = int(
                self.clamp(
                    target_spot_pos,
                    current_spot_pos - self.MAX_HEDGE_STEP,
                    current_spot_pos + self.MAX_HEDGE_STEP,
                )
            )
        else:
            target_spot_pos = self.damped_hedge_target(
                option_delta,
                current_spot_pos,
                limit=limit,
            )
        desired_change = target_spot_pos - current_spot_pos
        if desired_change == 0:
            return []
        best_bid, best_ask, bid_volume, ask_volume = spot_top
        mid = (best_bid + best_ask) / 2.0
        spread = best_ask - best_bid
        net_delta = option_delta + current_spot_pos
        post_trade_net_delta = net_delta + desired_change
        risk_reducing_hedge = abs(post_trade_net_delta) < abs(net_delta)
        orders: List[Order] = []
        if desired_change > 0:
            toxicity_ok = self.toxicity_allows_trade(
                product,
                "BUY",
                role="HEDGE",
                risk_reducing=force_hedge or allow_cross or risk_reducing_hedge,
            )
            if not toxicity_ok:
                return []
            qty = min(
                desired_change,
                self.SPOT_HEDGE_CLIP,
                ask_volume,
                self.remaining_buy(product, current_spot_pos),
            )
            if qty <= 0:
                return []
            cross_buy = (
                allow_cross
                or (
                    not force_hedge
                    and (abs(net_delta) > self.DELTA_SOFT_BAND or fair > best_ask)
                )
                or fair >= best_ask - self.SPOT_HEDGE_CROSS_FAIR_EDGE
            )
            if cross_buy:
                price = best_ask
            elif spread > 1:
                price = min(best_bid + 1, best_ask - 1)
            else:
                price = best_bid
            orders.append(Order(product, int(price), int(qty)))
            return orders
        qty = min(
            -desired_change,
            self.SPOT_HEDGE_CLIP,
            bid_volume,
            self.remaining_sell(product, current_spot_pos),
        )
        if qty <= 0:
            return []
        toxicity_ok = self.toxicity_allows_trade(
            product,
            "SELL",
            role="HEDGE",
            risk_reducing=force_hedge or allow_cross or risk_reducing_hedge,
        )
        if not toxicity_ok:
            return []
        cross_sell = (
            allow_cross
            or (
                not force_hedge
                and (abs(net_delta) > self.DELTA_SOFT_BAND or fair < best_bid)
            )
            or fair <= best_bid + self.SPOT_HEDGE_CROSS_FAIR_EDGE
        )
        if cross_sell:
            price = best_bid
        elif spread > 1:
            price = max(best_ask - 1, best_bid + 1)
        else:
            price = best_ask
        orders.append(Order(product, int(price), -int(qty)))
        return orders
    def predict_velvet_family(
        self,
        state: TradingState,
        books: Dict[str, OrderDepth],
    ) -> Dict[str, object]:
        spot_top = self.routed_book_top(books, self.SPOT_PRODUCT)
        if spot_top is None:
            reason = "No Spot Data" if self.SPOT_PRODUCT not in books else "Spot Empty"
            return {
                "tradable": False,
                "reason": reason,
            }
        spot_bid, spot_ask, _, _ = spot_top
        spot_mid = (spot_bid + spot_ask) / 2.0
        nominal_t_years = self.tte_years(state.timestamp)
        t_years = self.effective_tte_years(
            state,
            spot_mid,
            nominal_t_years,
            books,
        )
        return {
            "tradable": True,
            "books": books,
            "spot_top": spot_top,
            "spot_mid": spot_mid,
            "t_years": t_years,
        }
    def trade_velvet_family(
        self,
        state: TradingState,
        prediction: Dict[str, object],
    ):
        result: Dict[str, List[Order]] = {}
        if not prediction.get("tradable"):
            return result, 0, str(prediction.get("reason", "No Velvet Data"))
        spot_top = prediction["spot_top"]
        books = prediction["books"]
        spot_mid = float(prediction["spot_mid"])
        t_years = float(prediction["t_years"])
        if not self.ENABLE_OPTIONS and self.ENABLE_PASSIVE_SPOT_MAKER:
            spot_orders = self.trade_velvet_spot_maker(state, spot_top)
            if spot_orders:
                result[self.SPOT_PRODUCT] = spot_orders
            return (
                result,
                0,
                f"SpotPassive pos={state.position.get(self.SPOT_PRODUCT, 0)} mid={spot_mid:.1f}",
            )
        option_orders, projected_option_delta = self.trade_velvet_options(
            state,
            spot_mid,
            t_years,
            spot_top,
            books,
        )
        result.update(option_orders)
        current_spot_position = state.position.get(self.SPOT_PRODUCT, 0)
        full_net_delta = projected_option_delta + current_spot_position
        tail_force_hedge = abs(full_net_delta) > self.MAX_FULL_NET_DELTA_FORCE
        hedge_ratio = (
            self.OPTION_TAIL_HEDGE_RATIO
            if tail_force_hedge
            else self.OPTION_HEDGE_RATIO
        )
        hedge_option_delta = projected_option_delta * hedge_ratio
        hedge_gap = hedge_option_delta + current_spot_position
        has_option_delta = abs(hedge_gap) > self.DELTA_DEADBAND
        spot_history_updated = False
        force_hedge = tail_force_hedge or abs(hedge_gap) > self.HEDGE_FORCE_THRESHOLD
        use_active_spot_hedge = has_option_delta and (
            force_hedge or not self.ENABLE_DELTA_AWARE_SPOT_MAKER
        )
        if use_active_spot_hedge:
            allow_cross_hedge = (
                abs(full_net_delta) > self.SPOT_HEDGE_CROSS_FULL_NET_DELTA
            )
            spot_orders = self.trade_velvet_spot_hedge(
                state,
                hedge_option_delta,
                spot_top,
                force_hedge=force_hedge,
                allow_cross=allow_cross_hedge,
            )
            spot_history_updated = True
            if spot_orders:
                result[self.SPOT_PRODUCT] = spot_orders
        if self.SPOT_PRODUCT not in result and self.ENABLE_PASSIVE_SPOT_MAKER:
            maker_orders: List[Order] = []
            if abs(projected_option_delta) <= self.DELTA_DEADBAND:
                if abs(current_spot_position) > self.SPOT_MAKER_FLAT_UNWIND_POS_LIMIT:
                    maker_orders = self.trade_velvet_spot_maker(
                        state,
                        spot_top,
                        target_position=0,
                        pos_limit=self.SPOT_MAKER_FLAT_UNWIND_POS_LIMIT,
                        clip=self.SPOT_MAKER_FLAT_UNWIND_CLIP,
                        update_history=not spot_history_updated,
                        target_side_only=True,
                    )
                else:
                    maker_orders = self.trade_velvet_spot_maker(
                        state,
                        spot_top,
                        update_history=not spot_history_updated,
                    )
            elif (
                self.ENABLE_DELTA_AWARE_SPOT_MAKER
                and abs(hedge_gap) <= self.HEDGE_FORCE_THRESHOLD
            ):
                target_spot_position = int(
                    round(
                        self.clamp(
                            -hedge_option_delta,
                            -self.POSITION_LIMITS[self.SPOT_PRODUCT],
                            self.POSITION_LIMITS[self.SPOT_PRODUCT],
                        )
                    )
                )
                maker_orders = self.trade_velvet_spot_maker(
                    state,
                    spot_top,
                    target_position=target_spot_position,
                    pos_limit=self.SPOT_MAKER_DELTA_POS_LIMIT,
                    clip=self.SPOT_MAKER_DELTA_CLIP,
                    update_history=not spot_history_updated,
                    target_side_only=abs(hedge_gap) > self.DELTA_SOFT_BAND,
                )
            if maker_orders:
                result[self.SPOT_PRODUCT] = maker_orders
        net_delta = full_net_delta
        sigma = self.median(list(self.market_iv_history)) if self.market_iv_history else self.SIGMA
        toxic_flow = self.get_toxicity_signal(self.SPOT_PRODUCT)
        return (
            result,
            0,
            self.pack_strategy_state(t_years, sigma, net_delta, toxic_flow),
        )
    def predict_hydrogel(
        self,
        state: TradingState,
        books: Dict[str, OrderDepth],
    ) -> Dict[str, object]:
        order_depth = books.get(self.HYDROGEL_PRODUCT)
        book = self.hydrogel_book_info(order_depth) if order_depth is not None else None
        if book is None:
            reason = (
                "No Hydrogel Data"
                if self.HYDROGEL_PRODUCT not in books
                else "Hydrogel Empty"
            )
            return {
                "tradable": False,
                "reason": reason,
            }
        self.update_hydrogel_mark_flow(state)
        self.hydrogel_obs += 1
        features = self.hydrogel_features(book)
        prob_up = self.predict_hydrogel_up(features)
        return {
            "tradable": True,
            "book": book,
            "features": features,
            "prob_up": prob_up,
            "obs": self.hydrogel_obs,
        }

    def trade_hydrogel(
        self,
        state: TradingState,
        prediction: Dict[str, object],
    ) -> Dict[str, List[Order]]:
        result: Dict[str, List[Order]] = {}
        if not self.ENABLE_HYDROGEL or not prediction.get("tradable"):
            return result

        product = self.HYDROGEL_PRODUCT
        book = prediction["book"]
        features = prediction["features"]
        prob_up = float(prediction["prob_up"])
        obs = int(prediction["obs"])
        position = state.position.get(product, 0)
        if position != self.hydrogel_prev_position:
            self.hydrogel_last_fill_obs = obs
        self.hydrogel_prev_position = position
        orders: List[Order] = []

        if obs <= self.HYDROGEL_WARMUP_OBS:
            self.record_hydrogel_history(book)
            return result

        target = self.hydrogel_target(features, prob_up, position)
        target = int(self.clamp(target, -self.HYDROGEL_MAX_TARGET, self.HYDROGEL_MAX_TARGET))
        target = int(
            self.clamp(
                target,
                position - self.HYDROGEL_MAX_STEP,
                position + self.HYDROGEL_MAX_STEP,
            )
        )

        self.quote_hydrogel_orders(orders, book, position, target, features, prob_up, obs)
        if orders:
            result[product] = orders
        self.record_hydrogel_history(book)
        return result

    def hydrogel_book_info(self, order_depth: Optional[OrderDepth]):
        if order_depth is None or not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders.keys())
        best_ask = min(order_depth.sell_orders.keys())
        if best_bid >= best_ask:
            return None
        bid_prices = sorted(order_depth.buy_orders.keys(), reverse=True)[:3]
        ask_prices = sorted(order_depth.sell_orders.keys())[:3]
        bid_vol_1 = abs(order_depth.buy_orders.get(best_bid, 0))
        ask_vol_1 = abs(order_depth.sell_orders.get(best_ask, 0))
        bid_depth_3 = sum(abs(order_depth.buy_orders.get(price, 0)) for price in bid_prices)
        ask_depth_3 = sum(abs(order_depth.sell_orders.get(price, 0)) for price in ask_prices)
        mid = (best_bid + best_ask) / 2.0
        denom_1 = bid_vol_1 + ask_vol_1
        denom_3 = bid_depth_3 + ask_depth_3
        if denom_1 > 0:
            obi_l1 = (bid_vol_1 - ask_vol_1) / denom_1
            micro = (best_ask * bid_vol_1 + best_bid * ask_vol_1) / denom_1
        else:
            obi_l1 = 0.0
            micro = mid
        obi_3 = (bid_depth_3 - ask_depth_3) / denom_3 if denom_3 > 0 else 0.0
        return {
            "best_bid": best_bid,
            "best_ask": best_ask,
            "bid_vol_1": bid_vol_1,
            "ask_vol_1": ask_vol_1,
            "mid": mid,
            "spread": best_ask - best_bid,
            "obi_l1": obi_l1,
            "obi_3": obi_3,
            "micro_dev": micro - mid,
        }

    def record_hydrogel_history(self, book) -> None:
        self.hydrogel_mids.append(float(book["mid"]))
        self.hydrogel_spreads.append(float(book["spread"]))
        self.hydrogel_obi.append(float(book["obi_l1"]))
        self.hydrogel_micro_dev.append(float(book["micro_dev"]))

    def hydrogel_mean(self, values) -> float:
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    def hydrogel_std(self, values) -> float:
        values = list(values)
        if len(values) < 2:
            return 1.0
        avg = self.hydrogel_mean(values)
        var = sum((x - avg) * (x - avg) for x in values) / len(values)
        return max(1.0, math.sqrt(var))

    def hydrogel_last(self, values, n: int):
        values = list(values)
        return values[-n:] if len(values) > n else values

    def hydrogel_sigmoid(self, x: float) -> float:
        if x > 30:
            return 1.0
        if x < -30:
            return 0.0
        return 1.0 / (1.0 + math.exp(-x))

    def hydrogel_mark_alpha(self, trader) -> float:
        # Re-estimated from 536953: Mark 14 had strongly positive directional
        # markout, Mark 38 was toxic to follow in HYDROGEL.
        if trader == "Mark 14":
            return 1.15
        if trader == "Mark 38":
            return -0.70
        if trader == "Mark 22":
            return 0.05
        return 0.0

    def update_hydrogel_mark_flow(self, state: TradingState) -> None:
        timestamp = getattr(state, "timestamp", 0)
        if self.hydrogel_last_mark_flow_ts is not None:
            dt = max(0, timestamp - self.hydrogel_last_mark_flow_ts)
            if dt > 0:
                self.hydrogel_mark_flow *= math.exp(-dt / self.HYDROGEL_MARK_FLOW_DECAY_TICKS)
                if abs(self.hydrogel_mark_flow) < 0.03:
                    self.hydrogel_mark_flow = 0.0
        self.hydrogel_last_mark_flow_ts = timestamp

        trades = []
        market_trades = getattr(state, "market_trades", None) or {}
        if isinstance(market_trades, dict):
            trades = market_trades.get(self.HYDROGEL_PRODUCT, []) or []

        impulse = 0.0
        for trade in trades:
            buyer = getattr(trade, "buyer", None)
            seller = getattr(trade, "seller", None)
            if buyer == self.OWN_USER_ID or seller == self.OWN_USER_ID:
                continue
            qty = abs(getattr(trade, "quantity", 0) or 0)
            if qty <= 0:
                continue
            size = math.sqrt(min(float(qty), 36.0))
            impulse += self.hydrogel_mark_alpha(buyer) * size
            impulse -= self.hydrogel_mark_alpha(seller) * size
        if impulse != 0.0:
            self.hydrogel_mark_flow = self.clamp(
                self.hydrogel_mark_flow + impulse,
                -self.HYDROGEL_MARK_FLOW_CAP,
                self.HYDROGEL_MARK_FLOW_CAP,
            )

    def hydrogel_features(self, book) -> Dict[str, float]:
        mid = float(book["mid"])
        hist = list(self.hydrogel_mids)
        if len(hist) < 12:
            return {
                "mid": mid,
                "spread": float(book["spread"]),
                "obi_l1": float(book["obi_l1"]),
                "obi_3": float(book["obi_3"]),
                "micro_dev": float(book["micro_dev"]),
                "main_z": 0.0,
                "momentum_5": 0.0,
                "momentum_20": 0.0,
                "sma_diff_20_80": 0.0,
                "sma_diff_50_200": 0.0,
                "vol_80": 1.0,
                "mark_flow": self.hydrogel_mark_flow,
            }
        sma20 = self.hydrogel_mean(self.hydrogel_last(hist, self.HYDROGEL_FAST_WIN))
        sma50 = self.hydrogel_mean(self.hydrogel_last(hist, self.HYDROGEL_MID_WIN))
        sma80 = self.hydrogel_mean(self.hydrogel_last(hist, self.HYDROGEL_SLOW_WIN))
        sma200 = self.hydrogel_mean(self.hydrogel_last(hist, self.HYDROGEL_LONG_WIN))
        vol80 = self.hydrogel_std(self.hydrogel_last(hist, self.HYDROGEL_SLOW_WIN))
        fair = 0.72 * sma80 + 0.28 * sma20
        momentum5 = mid - hist[-5] if len(hist) >= 5 else 0.0
        momentum20 = mid - hist[-20] if len(hist) >= 20 else 0.0
        return {
            "mid": mid,
            "spread": float(book["spread"]),
            "obi_l1": float(book["obi_l1"]),
            "obi_3": float(book["obi_3"]),
            "micro_dev": float(book["micro_dev"]),
            "main_z": self.clamp((mid - fair) / vol80, -5.0, 5.0),
            "momentum_5": momentum5,
            "momentum_20": momentum20,
            "sma_diff_20_80": sma20 - sma80,
            "sma_diff_50_200": sma50 - sma200,
            "vol_80": vol80,
            "mark_flow": self.hydrogel_mark_flow,
        }

    def predict_hydrogel_up(self, features: Dict[str, float]) -> float:
        score = 0.0
        score += -0.70 * features["main_z"]
        score += -0.030 * self.clamp(features["sma_diff_20_80"], -40, 40)
        score += -0.015 * self.clamp(features["sma_diff_50_200"], -50, 50)
        score += -0.030 * self.clamp(features["momentum_5"], -30, 30)
        score += -0.015 * self.clamp(features["momentum_20"], -50, 50)
        score += 0.95 * features["obi_l1"]
        score += -0.18 * features["obi_3"]
        score += 0.070 * self.clamp(features["micro_dev"], -12, 12)
        score += self.HYDROGEL_MARK_FLOW_SCALE * self.clamp(
            features["mark_flow"],
            -self.HYDROGEL_MARK_FLOW_CAP,
            self.HYDROGEL_MARK_FLOW_CAP,
        )
        if features["spread"] >= self.HYDROGEL_MAX_SPREAD:
            score *= 0.55
        if features["vol_80"] > 12:
            score *= 0.80
        prob = self.hydrogel_sigmoid(score)
        return self.clamp(0.5 + (prob - 0.5) * 0.72, 0.01, 0.99)

    def hydrogel_target(self, features: Dict[str, float], prob_up: float, position: int) -> int:
        if features["spread"] > self.HYDROGEL_MAX_SPREAD:
            return int(0.50 * position)
        prob_down = 1.0 - prob_up
        target = 0
        if prob_up >= self.HYDROGEL_SIGNAL_TH:
            strength = self.clamp((prob_up - self.HYDROGEL_SIGNAL_TH) / 0.08, 0.0, 1.0)
            target = int(round(30 + 12 * strength))
        elif prob_down >= self.HYDROGEL_SIGNAL_TH:
            strength = self.clamp((prob_down - self.HYDROGEL_SIGNAL_TH) / 0.08, 0.0, 1.0)
            target = -int(round(30 + 12 * strength))
        elif position > 0 and prob_up < self.HYDROGEL_EXIT_TH:
            target = int(0.35 * position)
        elif position < 0 and prob_down < self.HYDROGEL_EXIT_TH:
            target = int(0.35 * position)
        else:
            return position

        # Do not fight fresh momentum; 536953 lost heavily by crossing into moves.
        if target > position and features["momentum_20"] < -10:
            return min(position, 0)
        if target < position and features["momentum_20"] > 10:
            return max(position, 0)

        if abs(target) > self.HYDROGEL_LARGE_POS:
            direction = 1 if target > 0 else -1
            mark_ok = direction * features["mark_flow"] > 0.55
            book_ok = (
                direction > 0
                and (features["obi_l1"] > 0.08 or features["micro_dev"] > 0.5)
            ) or (
                direction < 0
                and (features["obi_l1"] < -0.08 or features["micro_dev"] < -0.5)
            )
            z_ok = (
                direction > 0
                and features["main_z"] < -0.55
            ) or (
                direction < 0
                and features["main_z"] > 0.55
            )
            if not (mark_ok or (book_ok and z_ok)):
                target = direction * self.HYDROGEL_LARGE_POS
        return int(self.clamp(target, -self.HYDROGEL_MAX_TARGET, self.HYDROGEL_MAX_TARGET))

    def quote_hydrogel_orders(
        self,
        orders: List[Order],
        book,
        position: int,
        target: int,
        features: Dict[str, float],
        prob_up: float,
        obs: int,
    ) -> None:
        if obs - self.hydrogel_last_trade_obs < 1:
            return
        delta = target - position
        if abs(delta) < 2:
            return
        best_bid = int(book["best_bid"])
        best_ask = int(book["best_ask"])
        spread = int(book["spread"])
        if spread < self.HYDROGEL_MIN_SPREAD:
            return
        risk_reducing = (position > 0 and delta < 0) or (position < 0 and delta > 0)
        clip = self.HYDROGEL_EXIT_CLIP if risk_reducing else self.HYDROGEL_CLIP
        qty = int(min(abs(delta), clip))
        if qty <= 0:
            return
        direction = 1 if delta > 0 else -1
        directional_prob = prob_up if direction > 0 else 1.0 - prob_up
        book_confirm = (
            direction > 0
            and (features["obi_l1"] > 0.08 or features["micro_dev"] > 0.5)
        ) or (
            direction < 0
            and (features["obi_l1"] < -0.08 or features["micro_dev"] < -0.5)
        )
        z_confirm = (
            direction > 0
            and features["main_z"] < -0.55
        ) or (
            direction < 0
            and features["main_z"] > 0.55
        )
        mark_confirm = direction * features["mark_flow"] > 0.55
        fill_recovery = obs - self.hydrogel_last_fill_obs >= self.HYDROGEL_FILL_RECOVERY_OBS
        recovery_quote = (
            fill_recovery
            and directional_prob >= self.HYDROGEL_STRONG_QUOTE_TH
            and (mark_confirm or (book_confirm and z_confirm))
        )
        improve = (
            self.HYDROGEL_STRONG_PRICE_IMPROVE
            if recovery_quote
            else self.HYDROGEL_PRICE_IMPROVE
        )

        if delta > 0:
            qty = min(qty, self.HYDROGEL_LIMIT - position)
            if qty <= 0:
                return
            price = min(best_ask - 1, best_bid + improve)
            orders.append(Order(self.HYDROGEL_PRODUCT, int(price), int(qty)))
        else:
            qty = min(qty, self.HYDROGEL_LIMIT + position)
            if qty <= 0:
                return
            price = max(best_bid + 1, best_ask - improve)
            orders.append(Order(self.HYDROGEL_PRODUCT, int(price), -int(qty)))
        if orders:
            self.hydrogel_last_trade_obs = obs

    def merge_route_orders(
        self,
        base: Dict[str, List[Order]],
        extra: Dict[str, List[Order]],
    ) -> None:
        for product, orders in extra.items():
            if not orders:
                continue
            base.setdefault(product, []).extend(orders)
    def route_trades(self, state: TradingState):
        self.restore_strategy_state(state)
        books = self.route_order_books(state)
        self.update_counterparty_signals(state)
        velvet_prediction = self.predict_velvet_family(state, books)
        result, conversions, trader_data = self.trade_velvet_family(
            state,
            velvet_prediction,
        )
        hydrogel_prediction = self.predict_hydrogel(state, books)
        self.merge_route_orders(
            result,
            self.trade_hydrogel(state, hydrogel_prediction),
        )
        return result, conversions, trader_data
    def run(self, state: TradingState):
        return self.route_trades(state)