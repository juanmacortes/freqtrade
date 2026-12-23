"""
SolanaStarter: a simple short-term strategy for SOL and Solana-ecosystem coins.

Idea (15m candles, long only, spot):
  - Only buy when the coin is in a short-term uptrend (fast EMA above slow EMA,
    price above slow EMA).
  - Buy the dip inside that uptrend: RSI crosses back up through 40 after
    being oversold-ish.
  - Sell when RSI gets hot (> 70) or the trend breaks (fast EMA crosses below slow).
  - Hard stoploss at -5%, small trailing stop once in profit.

Fees matter a lot at this size. Coinbase's lowest tier is 0.6% maker / 1.2% taker
(ccxt defaults; check your own tier). A round trip with market orders costs ~2.4%,
so this strategy uses limit orders and its smallest ROI target (2%) is set above
the maker round trip (~1.2%).

This is a starting point to dry-run and backtest, not a tested money maker.
"""

import talib.abstract as ta
from pandas import DataFrame
from technical import qtpylib

from freqtrade.strategy import IntParameter, IStrategy


class SolanaStarter(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "15m"
    can_short = False

    # Take profit: 5% right away, 3% after 1h, 2% after 3h.
    minimal_roi = {
        "0": 0.05,
        "60": 0.03,
        "180": 0.02,
    }

    stoploss = -0.05

    # Once up 3%, trail 1.5% behind the high.
    trailing_stop = True
    trailing_stop_positive = 0.015
    trailing_stop_positive_offset = 0.03
    trailing_only_offset_is_reached = True

    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False

    # Coinbase returns at most 300 candles per request; keep warmup well below that.
    startup_candle_count = 100

    # Limit orders to get maker fees where possible.
    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}

    # Tunable later with hyperopt.
    buy_rsi = IntParameter(25, 50, default=40, space="buy")
    sell_rsi = IntParameter(60, 80, default=70, space="sell")

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema_fast"] = ta.EMA(dataframe, timeperiod=20)
        dataframe["ema_slow"] = ta.EMA(dataframe, timeperiod=50)
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        dataframe["volume_mean"] = dataframe["volume"].rolling(20).mean()
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            (
                (dataframe["ema_fast"] > dataframe["ema_slow"])
                & (dataframe["close"] > dataframe["ema_slow"])
                & qtpylib.crossed_above(dataframe["rsi"], self.buy_rsi.value)
                & (dataframe["volume"] > 0)
                & (dataframe["volume"] > dataframe["volume_mean"] * 0.5)
            ),
            ["enter_long", "enter_tag"],
        ] = (1, "rsi_dip_in_uptrend")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[
            ((dataframe["rsi"] > self.sell_rsi.value) & (dataframe["volume"] > 0)),
            ["exit_long", "exit_tag"],
        ] = (1, "rsi_hot")
        dataframe.loc[
            (
                qtpylib.crossed_below(dataframe["ema_fast"], dataframe["ema_slow"])
                & (dataframe["volume"] > 0)
            ),
            ["exit_long", "exit_tag"],
        ] = (1, "trend_break")
        return dataframe
