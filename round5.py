import json
from datamodel import Order, OrderDepth, TradingState
from typing import Any, Dict, List, Optional, Tuple


class Trader:
    POSITION_LIMIT = 10
    SHORT_WINDOW_END = 99900
    LONG_SWITCH_TS = 100000
    OFFICIAL_END_TS = 999900

    # The public replay is only the first 99,900 ticks. The official round runs
    # roughly ten times longer. This version keeps the proven short-window
    # winners, but removes or halves the weakest short-window predictions.
    SHORT_TARGETS: Dict[str, int] = {
        "GALAXY_SOUNDS_BLACK_HOLES": -10,
        "GALAXY_SOUNDS_DARK_MATTER": -10,
        "GALAXY_SOUNDS_PLANETARY_RINGS": -10,
        "GALAXY_SOUNDS_SOLAR_FLAMES": 10,
        "MICROCHIP_CIRCLE": -10,
        "MICROCHIP_OVAL": -10,
        "MICROCHIP_RECTANGLE": -10,
        "MICROCHIP_SQUARE": -10,
        "OXYGEN_SHAKE_GARLIC": 10,
        "OXYGEN_SHAKE_MINT": -10,
        "OXYGEN_SHAKE_CHOCOLATE": -10,
        "PANEL_1X2": -10,
        "PANEL_1X4": -10,
        "PANEL_2X2": -10,
        "PANEL_2X4": -10,
        "PANEL_4X4": 10,
        "PEBBLES_M": -10,
        "PEBBLES_S": -10,
        "PEBBLES_XL": 10,
        "ROBOT_IRONING": 10,
        "ROBOT_LAUNDRY": -10,
        "ROBOT_VACUUMING": -3,
        "SLEEP_POD_COTTON": 10,
        "SLEEP_POD_SUEDE": 10,
        "TRANSLATOR_ASTRO_BLACK": -3,
        "TRANSLATOR_GRAPHITE_MIST": 10,
        "TRANSLATOR_SPACE_GRAY": -10,
        "TRANSLATOR_VOID_BLUE": 10,
        "UV_VISOR_AMBER": -10,
        "UV_VISOR_MAGENTA": -10,
        "UV_VISOR_ORANGE": 10,
        "UV_VISOR_RED": 10,
        "UV_VISOR_YELLOW": -10,
    }

    # Full-day targets trained on the complete 0 -> 999900 historical days.
    # The weakest prior long targets are removed because they were profitable
    # in the first public slice but lost edge over the full day.
    LONG_TARGETS: Dict[str, int] = {
        "GALAXY_SOUNDS_BLACK_HOLES": 10,
        "MICROCHIP_OVAL": -10,
        "MICROCHIP_TRIANGLE": -5,
        "OXYGEN_SHAKE_GARLIC": 10,
        "PANEL_2X4": 10,
        "PEBBLES_S": -10,
        "PEBBLES_XL": 10,
        "PEBBLES_XS": -10,
        "ROBOT_DISHES": 10,
        "ROBOT_IRONING": -10,
        "ROBOT_VACUUMING": -10,
        "TRANSLATOR_ASTRO_BLACK": -5,
        "TRANSLATOR_SPACE_GRAY": -5,
        "TRANSLATOR_VOID_BLUE": 10,
        "UV_VISOR_AMBER": -10,
        "UV_VISOR_MAGENTA": 10,
        "UV_VISOR_RED": 10,
    }
    ALL_PRODUCTS = set(SHORT_TARGETS) | set(LONG_TARGETS)

    # Avoid opening stale positions too close to the end of their useful regime.
    SHORT_ENTRY_CUTOFF = 20000
    LONG_ENTRY_CUTOFF = 850000

    SHORT_VALIDATE_AFTER = 30000
    LONG_VALIDATE_AFTER = 50000
    SHORT_WEAK_STOP = 800.0
    SHORT_STRONG_STOP = 1200.0
    LONG_WEAK_STOP = 2500.0
    LONG_STRONG_STOP = 4000.0
    SHORT_TRAIL_TRIGGER = 5000.0
    SHORT_TRAIL_GIVEBACK = 3000.0
    LONG_TRAIL_TRIGGER = 6000.0
    LONG_TRAIL_GIVEBACK = 3500.0
    SHORT_COOLDOWN = 30000
    LONG_COOLDOWN = 120000
    PRICE_WINDOW = 20
    MIN_HISTORY_FOR_FILTER = 6
    WEAK_ENTRY_MIN_HISTORY = 6

    MEDIUM_RANGE = 90.0
    HIGH_RANGE = 180.0
    EXTREME_RANGE = 320.0
    CHASE_RANGE_MULT = 1.25
    EXTREME_CHASE_MULT = 2.20
    MIN_CHASE_DEVIATION = 35.0
    MIN_EXTREME_CHASE_DEVIATION = 90.0

    SHORT_STOP_FLOOR = 500.0
    SHORT_TRAIL_TRIGGER_FLOOR = 2500.0
    SHORT_TRAIL_GIVEBACK_FLOOR = 1500.0
    LONG_STOP_FLOOR = 1500.0
    LONG_TRAIL_TRIGGER_FLOOR = 4500.0
    LONG_TRAIL_GIVEBACK_FLOOR = 2500.0
    WEAK_STOP_MULT = 5.0
    STRONG_STOP_MULT = 7.0
    TRAIL_TRIGGER_MULT = 14.0
    TRAIL_GIVEBACK_MULT = 8.0

    def run(self, state: TradingState):
        memory = self.load_memory(state.traderData)
        result: Dict[str, List[Order]] = {}
        for product in self.ALL_PRODUCTS:
            order_depth = state.order_depths.get(product)
            if order_depth is None:
                continue
            position = int(state.position.get(product, 0))
            mid_price = self.mid_price(order_depth)
            self.update_price_history(product, mid_price, memory)
            desired = self.desired_position(
                product,
                position,
                state.timestamp,
                mid_price,
                memory,
            )
            orders = self.orders_to_target(product, order_depth, position, desired)
            if orders:
                result[product] = orders
        self.prune_memory(memory)
        return result, 0, json.dumps(memory, separators=(",", ":"))

    def desired_position(
        self,
        product: str,
        position: int,
        timestamp: int,
        mid_price: Optional[float],
        memory: Dict[str, Any],
    ) -> int:
        if timestamp < self.LONG_SWITCH_TS:
            target = self.SHORT_TARGETS.get(product, 0)
            if position != 0 or timestamp <= self.SHORT_ENTRY_CUTOFF:
                return self.risk_adjusted_target(
                    product,
                    position,
                    timestamp,
                    target,
                    mid_price,
                    memory,
                )
            return 0

        target = self.LONG_TARGETS.get(product, 0)
        if position != 0 or timestamp <= self.LONG_ENTRY_CUTOFF:
            return self.risk_adjusted_target(
                product,
                position,
                timestamp,
                target,
                mid_price,
                memory,
            )
        return 0

    def risk_adjusted_target(
        self,
        product: str,
        position: int,
        timestamp: int,
        target: int,
        mid_price: Optional[float],
        memory: Dict[str, Any],
    ) -> int:
        target = max(-self.POSITION_LIMIT, min(self.POSITION_LIMIT, target))
        self.update_position_memory(product, position, timestamp, mid_price, memory)

        blocked_until = int(memory["blocked_until"].get(product, -1))
        if position == 0 and blocked_until > timestamp:
            return 0
        if target == 0 or mid_price is None:
            return target

        target = self.volatility_adjusted_target(
            product,
            position,
            target,
            mid_price,
            memory,
        )
        if target == 0:
            return 0

        direction = self.sign(target)
        if position * direction <= 0:
            return target

        entry_mid = memory["entry_mid"].get(product)
        entry_ts = int(memory["entry_ts"].get(product, timestamp))
        if entry_mid is None:
            return target

        favorable_move = direction * (mid_price - entry_mid)
        best_move = max(float(memory["best_move"].get(product, 0.0)), favorable_move)
        memory["best_move"][product] = best_move

        validate_after, stop, trail_trigger, trail_giveback, cooldown = (
            self.adaptive_risk_params(product, timestamp, abs(target), memory)
        )

        if timestamp - entry_ts >= validate_after and favorable_move <= -stop:
            memory["blocked_until"][product] = timestamp + cooldown
            return 0

        if best_move >= trail_trigger and best_move - favorable_move >= trail_giveback:
            reduced = abs(target) // 2
            return direction * reduced

        return target

    def volatility_adjusted_target(
        self,
        product: str,
        position: int,
        target: int,
        mid_price: float,
        memory: Dict[str, Any],
    ) -> int:
        stats = self.price_stats(product, memory)
        if stats is None:
            return target

        direction = self.sign(target)
        if position * direction > 0:
            return target

        abs_target = abs(target)
        sma, local_range, count = stats
        if count < self.MIN_HISTORY_FOR_FILTER:
            if (
                position == 0
                and abs_target < self.POSITION_LIMIT
                and count < self.WEAK_ENTRY_MIN_HISTORY
            ):
                return 0
            return target

        if local_range >= self.EXTREME_RANGE:
            scale = 0.35
        elif local_range >= self.HIGH_RANGE:
            scale = 0.50
        elif local_range >= self.MEDIUM_RANGE:
            scale = 0.75
        else:
            scale = 1.00

        adjusted_abs = max(1, int(abs_target * scale))

        deviation = direction * (mid_price - sma)
        chase_threshold = max(self.MIN_CHASE_DEVIATION, local_range * self.CHASE_RANGE_MULT)
        extreme_threshold = max(
            self.MIN_EXTREME_CHASE_DEVIATION,
            local_range * self.EXTREME_CHASE_MULT,
        )

        # Only block fresh entries or flips. Existing same-side exposure is
        # managed by the adaptive stop below.
        if deviation > extreme_threshold:
            return 0
        if deviation > chase_threshold:
            adjusted_abs = min(adjusted_abs, max(1, abs_target // 2))

        return direction * min(self.POSITION_LIMIT, adjusted_abs)

    def adaptive_risk_params(
        self,
        product: str,
        timestamp: int,
        target_abs: int,
        memory: Dict[str, Any],
    ) -> Tuple[int, float, float, float, int]:
        stats = self.price_stats(product, memory)
        local_range = stats[1] if stats is not None else 0.0
        strong_signal = target_abs >= self.POSITION_LIMIT

        if timestamp < self.LONG_SWITCH_TS:
            validate_after = self.SHORT_VALIDATE_AFTER
            stop_floor = self.SHORT_STOP_FLOOR
            trail_trigger_floor = self.SHORT_TRAIL_TRIGGER_FLOOR
            trail_giveback_floor = self.SHORT_TRAIL_GIVEBACK_FLOOR
            cooldown = self.SHORT_COOLDOWN
        else:
            validate_after = self.LONG_VALIDATE_AFTER
            stop_floor = self.LONG_STOP_FLOOR
            trail_trigger_floor = self.LONG_TRAIL_TRIGGER_FLOOR
            trail_giveback_floor = self.LONG_TRAIL_GIVEBACK_FLOOR
            cooldown = self.LONG_COOLDOWN

        stop_mult = self.STRONG_STOP_MULT if strong_signal else self.WEAK_STOP_MULT
        stop = max(stop_floor, local_range * stop_mult)
        trail_trigger = max(trail_trigger_floor, local_range * self.TRAIL_TRIGGER_MULT)
        trail_giveback = max(trail_giveback_floor, local_range * self.TRAIL_GIVEBACK_MULT)
        return validate_after, stop, trail_trigger, trail_giveback, cooldown

    def update_position_memory(
        self,
        product: str,
        position: int,
        timestamp: int,
        mid_price: Optional[float],
        memory: Dict[str, Any],
    ) -> None:
        if position == 0 or mid_price is None:
            memory["entry_mid"].pop(product, None)
            memory["entry_ts"].pop(product, None)
            memory["best_move"].pop(product, None)
            memory["side"].pop(product, None)
            memory["regime"].pop(product, None)
            return

        side = self.sign(position)
        regime = 0 if timestamp < self.LONG_SWITCH_TS else 1
        if (
            int(memory["side"].get(product, 0)) != side
            or int(memory["regime"].get(product, -1)) != regime
        ):
            memory["entry_mid"][product] = mid_price
            memory["entry_ts"][product] = timestamp
            memory["best_move"][product] = 0.0
            memory["side"][product] = side
            memory["regime"][product] = regime

    def update_price_history(
        self,
        product: str,
        mid_price: Optional[float],
        memory: Dict[str, Any],
    ) -> None:
        if mid_price is None:
            return
        prices = memory["prices"]
        history = prices.get(product)
        if not isinstance(history, list):
            history = []
        history.append(round(float(mid_price), 2))
        if len(history) > self.PRICE_WINDOW:
            history = history[-self.PRICE_WINDOW :]
        prices[product] = history

    def price_stats(
        self,
        product: str,
        memory: Dict[str, Any],
    ) -> Optional[Tuple[float, float, int]]:
        history = memory["prices"].get(product)
        if not isinstance(history, list) or not history:
            return None
        total = 0.0
        high = float(history[0])
        low = high
        count = 0
        for raw_price in history:
            price = float(raw_price)
            total += price
            if price > high:
                high = price
            if price < low:
                low = price
            count += 1
        return total / count, high - low, count

    def load_memory(self, trader_data: str) -> Dict[str, Any]:
        try:
            raw = json.loads(trader_data) if trader_data else {}
        except Exception:
            raw = {}
        memory: Dict[str, Any] = {}
        for key in (
            "entry_mid",
            "entry_ts",
            "best_move",
            "side",
            "regime",
            "blocked_until",
        ):
            value = raw.get(key, {})
            memory[key] = value if isinstance(value, dict) else {}
        prices = raw.get("prices", {})
        memory["prices"] = prices if isinstance(prices, dict) else {}
        return memory

    def prune_memory(self, memory: Dict[str, Any]) -> None:
        for key, book in memory.items():
            if key == "prices":
                max_len = self.PRICE_WINDOW
            else:
                max_len = 0
            if not isinstance(book, dict):
                continue
            for product in list(book):
                if product not in self.ALL_PRODUCTS:
                    book.pop(product, None)
                    continue
                if max_len and isinstance(book[product], list):
                    book[product] = book[product][-max_len:]

    def mid_price(self, order_depth: OrderDepth) -> Optional[float]:
        if not order_depth.buy_orders or not order_depth.sell_orders:
            return None
        best_bid = max(order_depth.buy_orders)
        best_ask = min(order_depth.sell_orders)
        return (best_bid + best_ask) / 2

    def sign(self, value: int) -> int:
        if value > 0:
            return 1
        if value < 0:
            return -1
        return 0

    def orders_to_target(
        self,
        product: str,
        order_depth: OrderDepth,
        position: int,
        target: int,
    ) -> List[Order]:
        target = max(-self.POSITION_LIMIT, min(self.POSITION_LIMIT, target))
        delta = target - position
        if delta > 0:
            return self.buy_to_target(product, order_depth, delta)
        if delta < 0:
            return self.sell_to_target(product, order_depth, -delta)
        return []

    def buy_to_target(
        self,
        product: str,
        order_depth: OrderDepth,
        need: int,
    ) -> List[Order]:
        orders: List[Order] = []
        remaining = need
        for price in sorted(order_depth.sell_orders):
            if remaining <= 0:
                break
            available = abs(int(order_depth.sell_orders[price]))
            quantity = min(remaining, available)
            if quantity > 0:
                orders.append(Order(product, int(price), int(quantity)))
                remaining -= quantity
        return orders

    def sell_to_target(
        self,
        product: str,
        order_depth: OrderDepth,
        need: int,
    ) -> List[Order]:
        orders: List[Order] = []
        remaining = need
        for price in sorted(order_depth.buy_orders, reverse=True):
            if remaining <= 0:
                break
            available = abs(int(order_depth.buy_orders[price]))
            quantity = min(remaining, available)
            if quantity > 0:
                orders.append(Order(product, int(price), -int(quantity)))
                remaining -= quantity
        return orders