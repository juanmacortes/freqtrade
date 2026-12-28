"""
DipTopUp: invest a recurring top-up, buy more on dips, sell everything at +15%.

Daily candles, long only, spot. Each coin in the whitelist has its own budget:
  - `usd` is added to the budget on each top-up day (UTC), from `start_date` on.
  - One buy per top-up, sized by how far the last daily close is below its 90-day high:
    half the top-up near the high, then 1x / 2x / 3x after a 20% / 35% / 50% drop,
    limited to the cash that is left in the budget.
  - Sell all once a daily close is 15% above the average cost, fees included.
    The money goes back into the budget.
  - No stop-loss by default: a coin that keeps falling is held, so losses can be large.
    `stop_loss` under `topup` (0.5 = 50%) sells everything that far below the average cost,
    checked all day, and `stop_wait_days` is how long to wait before buying again.

Freqtrade has no recurring deposits. The wallet therefore has to hold the future top-ups
from the start, and this strategy only spends what has been "paid in" so far. Judge the
result by the "Top-ups" line in the log, not by freqtrade's profit on the whole wallet.

The top-up is set in the config:
    "topup": {"usd": 5, "days": ["mon", "tue", "wed", "thu", "fri"], "start_date": "2026-12-23"}

`sell_gain` (0.15) changes the sale target. With `"buy_dips": false` every buy is one top-up,
whatever the price, and money from a sale stays in cash instead of buying more.

`max_usd` caps what is ever paid in per coin, so it is also the most that can be lost. It is
required for live trading. Profit from sales is reinvested on top of it.

`test_sale_usd` sells that much once, shortly after the second buy, to prove early on that
real sales work. The money goes back into the budget.

Backtests since June 2021 made about as much as a savings account, and lost 68% on SOL in
2022. This is not a tested money maker.
"""

import logging
from datetime import UTC, date, datetime, timedelta

from pandas import DataFrame

from freqtrade.enums import RunMode
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy


logger = logging.getLogger(__name__)


STOP_REASON = "stop_loss_avg"
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def last_topup(day: date, weekdays: set[int]) -> date:
    """Latest top-up day up to and including day."""
    return next(d for d in (day - timedelta(days=i) for i in range(7)) if d.weekday() in weekdays)


def topups_paid(start: date, today: date, weekdays: set[int]) -> int:
    """Number of top-up days from start to today, both included."""
    if today < start:
        return 0
    weeks, extra = divmod((today - start).days + 1, 7)
    return weeks * len(weekdays) + sum(
        (start + timedelta(days=i)).weekday() in weekdays for i in range(extra)
    )


class DipTopUp(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "1d"
    can_short = False
    process_only_new_candles = True
    startup_candle_count = 90

    # Exits come only from custom_exit. Freqtrade's own stoploss is not used for the stop:
    # with repeated buys it moves up as the price falls and sells far too early.
    minimal_roi = {}
    stoploss = -0.99
    use_exit_signal = True

    position_adjustment_enable = True
    max_entry_position_adjustment = -1

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    lookback_days = 90
    sell_gain = 0.15
    # (drop from the high, each buy as a multiple of the top-up), shallow to deep.
    tiers = ((0.0, 0.5), (0.20, 1.0), (0.35, 2.0), (0.50, 3.0))
    # Worst-case (taker) fee, kept aside so a buy never costs more than its budget.
    fee_reserve = 0.012

    def bot_start(self, **kwargs) -> None:
        topup = self.config.get("topup", {})
        if "start_date" not in topup:
            raise ValueError('DipTopUp needs "topup": {"usd", "days", "start_date"} in the config')
        self.topup_usd = float(topup.get("usd", 5))
        self.topup_days = {WEEKDAYS.index(day) for day in topup.get("days", WEEKDAYS[:5])}
        self.start_date = date.fromisoformat(topup["start_date"])
        max_usd = topup.get("max_usd")
        if self.config.get("runmode") == RunMode.LIVE and not max_usd:
            raise ValueError('DipTopUp needs "max_usd" under "topup" to trade with real money')
        self.max_usd = float(max_usd) if max_usd else float("inf")
        self.sell_gain = float(topup.get("sell_gain", self.sell_gain))
        if not topup.get("buy_dips", True):
            self.tiers = ((0.0, 1.0),)
        self.stop_loss = topup.get("stop_loss")
        self.stop_wait = timedelta(days=topup.get("stop_wait_days", 0))
        self.test_sale_usd = float(topup.get("test_sale_usd", 0))
        self._logged: dict[str, date] = {}

    # --- Signals -----------------------------------------------------------------

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        high = dataframe["close"].rolling(self.lookback_days, min_periods=1).max()
        dataframe["drop"] = 1 - dataframe["close"] / high
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Always willing to buy: custom_stake_amount decides if a buy is due and its size.
        dataframe["enter_long"] = 1
        dataframe["enter_tag"] = "topup"
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe

    # --- Budget ------------------------------------------------------------------

    def paid_in(self, now: datetime) -> float:
        topups = topups_paid(self.start_date, now.date(), self.topup_days)
        return min(self.topup_usd * topups, self.max_usd)

    def budget_cash(self, pair: str, now: datetime) -> float:
        """Top-ups so far, plus realized profit, minus what is invested now."""
        # realized_profit also covers sales that filled only partly.
        profit = sum(t.realized_profit or 0.0 for t in Trade.get_trades_proxy(pair=pair))
        invested = sum(t.open_trade_value for t in Trade.get_trades_proxy(pair=pair, is_open=True))
        return self.paid_in(now) + profit - invested

    def bought_since_topup(self, pair: str, now: datetime) -> bool:
        topup = last_topup(now.date(), self.topup_days)
        return any(
            order.order_date_utc.date() >= topup
            for trade in Trade.get_trades_proxy(pair=pair)
            for order in trade.orders
            if order.ft_order_side == trade.entry_side and (order.ft_is_open or order.safe_filled)
        )

    def waiting_after_stop(self, pair: str, now: datetime) -> bool:
        return any(
            trade.exit_reason == STOP_REASON and now - trade.close_date_utc < self.stop_wait
            for trade in Trade.get_trades_proxy(pair=pair, is_open=False)
        )

    def test_sale_due(self, trade: Trade) -> bool:
        """One small sale, once a second buy has filled and enough is left to sell later."""
        if not self.test_sale_usd or trade.nr_of_successful_entries < 2:
            return False
        if trade.stake_amount < 3 * self.test_sale_usd:
            return False
        return not any(
            order.ft_order_side == trade.exit_side and (order.ft_is_open or order.safe_filled)
            for past in Trade.get_trades_proxy(pair=trade.pair)
            for order in past.orders
        )

    def stake_due(self, pair: str, now: datetime) -> tuple[float, float]:
        """Stake to buy now (0 if none is due) and the drop that sized it."""
        candle = self._last_candle(pair)
        if (
            candle is None
            or self.bought_since_topup(pair, now)
            or self.waiting_after_stop(pair, now)
        ):
            return 0.0, 0.0
        multiple = next(m for drop, m in reversed(self.tiers) if candle["drop"] >= drop)
        spend = min(self.topup_usd * multiple, self.budget_cash(pair, now))
        return max(0.0, spend / (1 + self.fee_reserve)), candle["drop"]

    def _last_candle(self, pair: str):
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        return None if dataframe.empty else dataframe.iloc[-1]

    def _target_reached(self, trade: Trade) -> bool:
        candle = self._last_candle(trade.pair)
        if candle is None or not trade.amount:
            return False
        # open_trade_value includes the entry fees.
        return candle["close"] * trade.amount >= trade.open_trade_value * (1 + self.sell_gain)

    def _stop_reached(self, trade: Trade, rate: float) -> bool:
        if not self.stop_loss or not trade.amount:
            return False
        return rate * trade.amount <= trade.open_trade_value * (1 - self.stop_loss)

    # --- Orders ------------------------------------------------------------------

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: float | None,
        max_stake: float,
        leverage: float,
        entry_tag: str | None,
        side: str,
        **kwargs,
    ) -> float:
        stake, _ = self.stake_due(pair, current_time)
        if not stake or stake >= (min_stake or 0.0):
            return stake
        # Freqtrade asks about $1.50 for a first buy. With a small top-up, half of it is less
        # than that: buy the minimum, but only if the budget can pay for it.
        budget = self.budget_cash(pair, current_time) / (1 + self.fee_reserve)
        return min_stake if min_stake <= budget else 0.0

    def adjust_trade_position(
        self,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        min_stake: float | None,
        max_stake: float,
        current_entry_rate: float,
        current_exit_rate: float,
        current_entry_profit: float,
        current_exit_profit: float,
        **kwargs,
    ) -> float | tuple[float | None, str | None] | None:
        if (
            trade.has_open_orders
            or self._target_reached(trade)
            or self._stop_reached(trade, current_exit_rate)
        ):
            return None
        if self.test_sale_due(trade):
            return -self.test_sale_usd, "test_sale"
        stake, drop = self.stake_due(trade.pair, current_time)
        if not stake or stake < (min_stake or 0.0):
            return None
        return stake, f"dip_{drop:.0%}" if len(self.tiers) > 1 else "topup"

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> str | bool | None:
        if self._stop_reached(trade, current_rate):
            return STOP_REASON
        return f"up_{self.sell_gain * 100:.0f}pct" if self._target_reached(trade) else None

    def custom_exit_price(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        proposed_rate: float,
        current_profit: float,
        exit_tag: str | None,
        **kwargs,
    ) -> float:
        # A stop should fill right away: a limit below the market sells at the best bids.
        return proposed_rate * 0.98 if exit_tag == STOP_REASON else proposed_rate

    # --- Reporting ---------------------------------------------------------------

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """Log once a day what the top-ups are worth."""
        if self.config["runmode"].value not in ("live", "dry_run"):
            return
        now = current_time.astimezone(UTC)
        for pair in self.dp.current_whitelist():
            candle = self._last_candle(pair)
            if candle is None or self._logged.get(pair) == now.date():
                continue
            self._logged[pair] = now.date()
            coins = sum(t.amount for t in Trade.get_trades_proxy(pair=pair, is_open=True))
            cash, paid = self.budget_cash(pair, now), self.paid_in(now)
            value = cash + coins * candle["close"]
            result = f"{value / paid - 1:+.1%}" if paid else "first top-up not due yet"
            logger.info(
                f"Top-ups {pair}: paid in ${paid:.2f}, now worth ${value:.2f} ({result}), "
                f"cash ${cash:.2f}, {candle['drop']:.0%} below the {self.lookback_days}-day high"
            )
