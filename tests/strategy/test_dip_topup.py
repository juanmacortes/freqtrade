from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pandas import DataFrame

from freqtrade.enums import RunMode
from freqtrade.resolvers import StrategyResolver


WEEKDAYS = ["mon", "tue", "wed", "thu", "fri"]
TUESDAY = datetime(2026, 12, 29, 0, 5, tzinfo=UTC)


@pytest.fixture
def strategy(default_conf):
    default_conf.update(
        {
            "strategy": "DipTopUp",
            "strategy_path": str(Path(__file__).parents[2] / "user_data/strategies"),
            "topup": {"usd": 5, "days": WEEKDAYS, "start_date": "2026-12-23"},
        }
    )
    strategy = StrategyResolver.load_strategy(default_conf)
    strategy.bot_start()
    return strategy


def set_state(mocker, strategy, *, drop=0.0, close=100.0, trades=()):
    candles = DataFrame({"close": [close], "drop": [drop]})
    strategy.dp = MagicMock()
    strategy.dp.get_analyzed_dataframe.return_value = (candles, None)

    def get_trades_proxy(*, pair=None, is_open=None, **kwargs):
        return [t for t in trades if is_open is None or t.is_open == is_open]

    trade_class = strategy.stake_due.__func__.__globals__["Trade"]
    mocker.patch.object(trade_class, "get_trades_proxy", side_effect=get_trades_proxy)


def make_trade(bought: datetime, *, value=5.0, amount=0.05, is_open=True, profit=None, filled=1.0):
    order = SimpleNamespace(
        order_date_utc=bought, ft_order_side="buy", ft_is_open=False, safe_filled=filled
    )
    return SimpleNamespace(
        pair="SOL/USD",
        is_open=is_open,
        entry_side="buy",
        orders=[order],
        open_trade_value=value,
        amount=amount,
        realized_profit=profit,
    )


@pytest.mark.parametrize(
    "today,expected",
    [
        (date(2026, 12, 22), 0),  # before the start
        (date(2026, 12, 23), 1),  # Wednesday
        (date(2026, 12, 25), 3),
        (date(2026, 12, 27), 3),  # weekend adds nothing
        (date(2026, 12, 28), 4),
        (date(2027, 1, 6), 11),
    ],
)
def test_paid_in(strategy, today, expected):
    now = datetime(today.year, today.month, today.day, 12, tzinfo=UTC)
    assert strategy.paid_in(now) == 5 * expected


def test_max_usd_caps_what_is_paid_in(strategy):
    strategy.config["topup"]["max_usd"] = 25
    strategy.bot_start()
    assert strategy.paid_in(datetime(2026, 12, 28, tzinfo=UTC)) == 20
    assert strategy.paid_in(datetime(2027, 6, 1, tzinfo=UTC)) == 25


def test_live_needs_max_usd(strategy):
    strategy.config["runmode"] = RunMode.LIVE
    with pytest.raises(ValueError, match="max_usd"):
        strategy.bot_start()


@pytest.mark.parametrize(
    "drop,spend", [(0.0, 2.5), (0.19, 2.5), (0.20, 5.0), (0.35, 10.0), (0.50, 15.0), (0.9, 15.0)]
)
def test_stake_grows_with_the_dip(mocker, strategy, drop, spend):
    set_state(mocker, strategy, drop=drop)  # 5 top-ups paid in, nothing bought
    assert strategy.stake_due("SOL/USD", TUESDAY)[0] == pytest.approx(spend / 1.012)


def test_stake_is_limited_to_the_budget(mocker, strategy):
    monday = datetime(2026, 12, 28, 0, 5, tzinfo=UTC)
    set_state(mocker, strategy, drop=0.6, trades=[make_trade(monday, value=22.0)])
    assert strategy.stake_due("SOL/USD", TUESDAY)[0] == pytest.approx(3 / 1.012)


def test_closed_profit_returns_to_the_budget(mocker, strategy):
    set_state(mocker, strategy, trades=[make_trade(TUESDAY, is_open=False, profit=4.0)])
    assert strategy.budget_cash("SOL/USD", TUESDAY) == pytest.approx(29)


def test_one_buy_per_topup(mocker, strategy):
    friday = datetime(2026, 12, 25, 0, 5, tzinfo=UTC)
    sunday = datetime(2026, 12, 27, 9, 0, tzinfo=UTC)
    monday = datetime(2026, 12, 28, 0, 5, tzinfo=UTC)
    set_state(mocker, strategy, trades=[make_trade(friday)])
    assert strategy.stake_due("SOL/USD", sunday)[0] == 0
    assert strategy.stake_due("SOL/USD", monday)[0] > 0

    # An order that was cancelled without filling does not use up the top-up.
    set_state(mocker, strategy, trades=[make_trade(friday, filled=0.0)])
    assert strategy.stake_due("SOL/USD", sunday)[0] > 0


@pytest.mark.parametrize("close,expected", [(114.9, None), (115.1, "up_15pct")])
def test_sells_at_15_percent_over_cost(mocker, strategy, close, expected):
    set_state(mocker, strategy, close=close)
    trade = make_trade(TUESDAY)  # 0.05 coins for $5 = $100 each, fees included
    assert strategy.custom_exit("SOL/USD", trade, TUESDAY, close, 0.0) == expected
