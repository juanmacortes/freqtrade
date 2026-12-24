import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest


USER_DATA = Path(__file__).parents[2] / "user_data"
spec = importlib.util.spec_from_file_location("coinbase_live", USER_DATA / "coinbase_live.py")
coinbase_live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coinbase_live)
CheckFailed = coinbase_live.CheckFailed


@pytest.fixture
def config():
    config = json.loads(coinbase_live.CONFIG.read_text())
    config["topup"]["start_date"] = "2026-12-28"
    return config


@pytest.fixture
def exchange():
    exchange = MagicMock()
    exchange.v3PrivateGetBrokerageKeyPermissions.return_value = {
        "can_trade": True,
        "can_transfer": False,
        "portfolio_type": "CONSUMER",
    }
    exchange.v3PrivateGetBrokerageTransactionSummary.return_value = {
        "fee_tier": {"maker_fee_rate": "0.006", "taker_fee_rate": "0.012"}
    }
    exchange.v3PrivatePostBrokerageOrdersPreview.return_value = {"errs": []}
    exchange.markets = {"SOL/USDC": {"id": "SOL-USDC", "active": True}}
    exchange.fetch_balance.return_value = {"free": {"USDC": 25.0}}
    exchange.fetch_order_book.return_value = {"bids": [[60.0, 1]]}
    return exchange


def test_shipped_config_cannot_start_without_a_date():
    with pytest.raises(CheckFailed, match="start_date"):
        coinbase_live.check_config(json.loads(coinbase_live.CONFIG.read_text()))


@pytest.mark.parametrize(
    "change,error",
    [
        (lambda c: c.update(dry_run=True), "dry_run"),
        (lambda c: c["topup"].pop("max_usd"), "max_usd is missing"),
        (lambda c: c.update(available_capital=100), "available_capital"),
        (lambda c: c["topup"].pop("stop_loss"), "stop_loss"),
        (lambda c: c["exchange"]["pair_whitelist"].append("ETH/USDC"), "one coin"),
    ],
)
def test_config_refused(config, change, error):
    coinbase_live.check_config(config)
    change(config)
    with pytest.raises(CheckFailed, match=error):
        coinbase_live.check_config(config)


@pytest.mark.parametrize(
    "change,error",
    [
        ({"can_transfer": True}, "move money out"),
        ({"can_trade": False}, "not allowed to trade"),
        ({"portfolio_type": "DEFAULT"}, "main portfolio"),
    ],
)
def test_key_refused(config, exchange, change, error):
    exchange.v3PrivateGetBrokerageKeyPermissions.return_value.update(change)
    with pytest.raises(CheckFailed, match=error):
        coinbase_live.check_account(exchange, config)


def test_check_never_places_an_order(config, exchange):
    assert coinbase_live.check_account(exchange, config)
    exchange.v3PrivatePostBrokerageOrdersPreview.assert_called_once()
    exchange.create_order.assert_not_called()
    exchange.v3PrivatePostBrokerageOrders.assert_not_called()


def test_wrong_key_type_refused(tmp_path):
    key = tmp_path / "key.json"
    key.write_text(json.dumps({"name": "x", "privateKey": "bm90LWVjZHNh"}))
    with pytest.raises(CheckFailed, match="ECDSA"):
        coinbase_live.load_key(key)
