from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pandas import DataFrame

from freqtrade.configuration.load_config import load_from_files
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
        exit_reason=None,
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


@pytest.mark.parametrize("days,buys", [(29, False), (30, True)])
def test_waits_after_a_stop(mocker, strategy, days, buys):
    strategy.config["topup"]["stop_wait_days"] = 30
    strategy.bot_start()
    trade = make_trade(datetime(2026, 11, 1, tzinfo=UTC), is_open=False, profit=0.0)
    trade.exit_reason = "stop_loss_avg"
    trade.close_date_utc = TUESDAY - timedelta(days=days)
    set_state(mocker, strategy, trades=[trade])
    assert (strategy.stake_due("SOL/USD", TUESDAY)[0] > 0) == buys


def test_one_test_sale_after_second_buy(mocker, strategy):
    strategy.config["topup"]["test_sale_usd"] = 2.5
    strategy.bot_start()
    trade = make_trade(TUESDAY)
    trade.exit_side, trade.stake_amount, trade.nr_of_successful_entries = "sell", 4.94, 1
    set_state(mocker, strategy, trades=[trade])
    assert not strategy.test_sale_due(trade)
    trade.stake_amount, trade.nr_of_successful_entries = 9.88, 2
    assert strategy.test_sale_due(trade)
    trade.orders.append(SimpleNamespace(ft_order_side="sell", ft_is_open=False, safe_filled=0.04))
    assert not strategy.test_sale_due(trade)


@pytest.mark.parametrize("rate,expected", [(50.1, None), (49.9, "stop_loss_avg")])
def test_stop_is_measured_from_average_cost(mocker, strategy, rate, expected):
    strategy.config["topup"]["stop_loss"] = 0.5
    strategy.bot_start()
    set_state(mocker, strategy, close=60.0)
    assert strategy.custom_exit("SOL/USD", make_trade(TUESDAY), TUESDAY, rate, -0.5) == expected


@pytest.mark.parametrize("close,expected", [(134.9, None), (135.1, "up_35pct")])
def test_flat_topup_with_higher_target(mocker, strategy, close, expected):
    strategy.config["topup"] |= {"buy_dips": False, "sell_gain": 0.35}
    strategy.bot_start()
    trade = make_trade(TUESDAY - timedelta(days=1), value=5.0, amount=0.05)
    set_state(mocker, strategy, drop=0.6, close=close, trades=[trade])

    stake, _ = strategy.stake_due("SOL/USD", TUESDAY)

    assert stake * 1.012 == pytest.approx(5)
    assert strategy.custom_exit("SOL/USD", trade, TUESDAY, close, 0.1) == expected


def test_flat_35_config_is_fake_money_only():
    path = Path(__file__).parents[2] / "user_data/coinbase_flat_topup_35.json"
    config = load_from_files([str(path)])

    assert config["dry_run"] is True
    assert config["exchange"]["key"] == config["exchange"]["secret"] == ""
    assert config["topup"] == {
        "usd": 5,
        "days": WEEKDAYS,
        "start_date": "2026-12-24",
        "buy_dips": False,
        "sell_gain": 0.35,
        "stop_loss": 0.5,
        "stop_wait_days": 30,
    }


@pytest.mark.parametrize("today,spend", [(TUESDAY, 1.5), (TUESDAY - timedelta(days=7), 0.0)])
def test_small_first_buy_is_raised_to_the_minimum(mocker, strategy, today, spend):
    # Half of a $2.50 top-up is below the minimum; before the start there is no budget at all.
    strategy.config["topup"]["usd"] = 2.5
    strategy.bot_start()
    set_state(mocker, strategy, drop=0.05)
    stake = strategy.custom_stake_amount("ETH/USD", today, 100, 5, 1.5, 1500, 1, None, "long")
    assert stake == pytest.approx(spend)


def test_sol_eth_config_splits_the_money_and_is_fake():
    path = Path(__file__).parents[2] / "user_data/coinbase_sol_eth_topup.json"
    config = load_from_files([str(path)])
    pairs = config["exchange"]["pair_whitelist"]
    assert config["dry_run"] is True
    assert pairs == ["SOL/USD", "ETH/USD"]
    assert config["topup"]["usd"] * len(pairs) == 5
    assert config["max_open_trades"] == len(pairs)
