"""
Safety check and launcher for running DipTopUp with real money on Coinbase.

    python user_data/coinbase_live.py check    # read-only, never places an order
    python user_data/coinbase_live.py start    # check, ask for confirmation, then trade
    python user_data/coinbase_live.py status
    python user_data/coinbase_live.py stop     # stops the bot, does not sell the coins

The Coinbase API key is read from user_data/secrets/coinbase_key.json, the file that
Coinbase lets you download ({"name": "...", "privateKey": "..."}). It is passed to the bot
through its environment and is never printed or written anywhere else.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import ccxt


USER_DATA = Path(__file__).resolve().parent
ROOT = USER_DATA.parent
CONFIG = USER_DATA / "coinbase_dip_topup_live.json"
KEY_FILE = USER_DATA / "secrets" / "coinbase_key.json"
PID_FILE = USER_DATA / "dip_topup_live.pid"
LOG_FILE = USER_DATA / "logs" / "dip_topup_live.log"


class CheckFailed(Exception):
    pass


def load_key(path: Path = KEY_FILE) -> tuple[str, str]:
    if not path.exists():
        raise CheckFailed(f"No API key file at {path}")
    path.chmod(0o600)
    try:
        data = json.loads(path.read_text())
        name, secret = data["name"], data["privateKey"]
    except (ValueError, KeyError, TypeError):
        raise CheckFailed("The key file is not the JSON file downloaded from Coinbase") from None
    if not secret.startswith("-----BEGIN"):
        raise CheckFailed("Wrong key type. Create the key with the ECDSA signature algorithm")
    return name, secret


def check_config(config: dict) -> None:
    topup = config["topup"]
    if config["dry_run"]:
        raise CheckFailed("dry_run is on in the live config")
    if not topup.get("max_usd"):
        raise CheckFailed("max_usd is missing from the live config")
    if config.get("available_capital") != topup["max_usd"]:
        raise CheckFailed("available_capital must equal max_usd")
    if not 0 < topup.get("stop_loss", 0) < 1:
        raise CheckFailed("stop_loss is missing from the live config")
    if len(config["exchange"]["pair_whitelist"]) != 1:
        raise CheckFailed("The spending cap is per coin, so the live config must have one coin")
    try:
        date.fromisoformat(topup["start_date"])
    except ValueError:
        raise CheckFailed("Set start_date in the live config to the first top-up day") from None


def check_account(exchange, config: dict) -> list[str]:
    """Verify key, portfolio and balance, and preview a buy. Returns the findings."""
    pair, currency = config["exchange"]["pair_whitelist"][0], config["stake_currency"]
    max_usd, topup = config["topup"]["max_usd"], config["topup"]["usd"]

    key = exchange.v3PrivateGetBrokerageKeyPermissions()
    if key["can_transfer"]:
        raise CheckFailed("This key can move money out. Create one with transfer turned off")
    if not key["can_trade"]:
        raise CheckFailed("This key is not allowed to trade")
    if key["portfolio_type"] != "CONSUMER":
        raise CheckFailed(
            "This key is for your main portfolio. Create one for a separate portfolio that "
            f"holds only the ${max_usd:g} for this test"
        )
    found = ["Key can trade, cannot move money out, and only sees its own portfolio"]

    exchange.load_markets()
    market = exchange.markets.get(pair)
    if not market or not market["active"]:
        raise CheckFailed(f"{pair} is not open for trading in this account")

    free = exchange.fetch_balance()["free"].get(currency) or 0.0
    found.append(f"{currency} available in this portfolio: {free:.2f}")
    if free > max_usd * 1.02:
        found.append(f"NOTE: that is above the ${max_usd:g} cap. The bot leaves the rest alone")
    if free < topup:
        found.append(f"NOTE: that is less than one ${topup:g} top-up, so the bot cannot buy")

    fees = exchange.v3PrivateGetBrokerageTransactionSummary()["fee_tier"]
    found.append(
        f"Your fees: {float(fees['maker_fee_rate']):.2%} maker, "
        f"{float(fees['taker_fee_rate']):.2%} taker"
    )

    if free >= topup:
        bid = exchange.fetch_order_book(pair, 1)["bids"][0][0]
        preview = exchange.v3PrivatePostBrokerageOrdersPreview(
            {
                "product_id": market["id"],
                "side": "BUY",
                "order_configuration": {
                    "limit_limit_gtc": {
                        "base_size": exchange.amount_to_precision(pair, topup / 1.012 / bid),
                        "limit_price": exchange.price_to_precision(pair, bid),
                        "post_only": False,
                    }
                },
            }
        )
        if preview.get("errs"):
            raise CheckFailed(f"Coinbase would refuse the order: {', '.join(preview['errs'])}")
        found.append(
            f"Coinbase accepts a test preview of a ${topup:g} {pair} buy (nothing was ordered)"
        )
    return found


def run_checks() -> tuple[dict, tuple[str, str]]:
    config = json.loads(CONFIG.read_text())
    check_config(config)
    name, secret = load_key()
    options = config["exchange"]["ccxt_config"]
    exchange = ccxt.coinbase({**options, "apiKey": name, "secret": secret})
    try:
        for line in check_account(exchange, config):
            print(f"  {line}")
    except ccxt.AuthenticationError:
        raise CheckFailed("Coinbase rejected the key") from None
    except ccxt.BaseError as e:
        raise CheckFailed(f"Coinbase returned an error: {e}") from None
    return config, (name, secret)


def running_pid() -> int | None:
    try:
        pid = int(PID_FILE.read_text())
        command = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            check=False,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, ValueError):
        return None
    return pid if CONFIG.name in command else None


def start() -> None:
    if pid := running_pid():
        raise CheckFailed(f"The live bot is already running (pid {pid})")
    config, (name, secret) = run_checks()
    topup = config["topup"]
    print(
        f"\nThis trades REAL money: ${topup['usd']:g} per top-up, at most "
        f"${topup['max_usd']:g} paid in, from {topup['start_date']}. You could lose all of it.\n"
        f"It sells at +15%, or {topup['stop_loss']:.0%} below your average price."
    )
    if input("Type REAL MONEY to start: ").strip() != "REAL MONEY":
        raise CheckFailed("Not confirmed, so nothing was started")

    LOG_FILE.parent.mkdir(exist_ok=True)
    command = [sys.executable, "-m", "freqtrade", "trade", "-c", str(CONFIG)]
    command += ["--userdir", str(USER_DATA), "--logfile", str(LOG_FILE)]
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env={**os.environ, "FREQTRADE__EXCHANGE__KEY": name, "FREQTRADE__EXCHANGE__SECRET": secret},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    PID_FILE.write_text(str(process.pid))
    if caffeinate := shutil.which("caffeinate"):  # keep the Mac awake while the bot runs
        subprocess.Popen([caffeinate, "-is", "-w", str(process.pid)], start_new_session=True)
    time.sleep(10)
    if process.poll() is not None:
        raise CheckFailed(f"The bot stopped right away. See {LOG_FILE}")
    print(f"Running with real money (pid {process.pid}). Log: {LOG_FILE}")


def status() -> None:
    pid = running_pid()
    print(f"Running (pid {pid})" if pid else "Not running")
    if LOG_FILE.exists():
        lines = [line for line in LOG_FILE.read_text().splitlines() if "Top-ups " in line]
        print("\n".join(lines[-5:]))


def stop() -> None:
    pid = running_pid()
    if not pid:
        raise CheckFailed("The live bot is not running")
    os.kill(pid, signal.SIGINT)
    for _ in range(30):
        if not running_pid():
            PID_FILE.unlink(missing_ok=True)
            print("Stopped. Open orders were cancelled. Your coins stay on Coinbase")
            return
        time.sleep(1)
    raise CheckFailed(f"The bot has not stopped yet (pid {pid})")


def main() -> int:
    actions = {"check": run_checks, "start": start, "status": status, "stop": stop}
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        print(__doc__)
        return 2
    try:
        actions[sys.argv[1]]()
    except CheckFailed as e:
        print(f"STOP: {e}")
        return 1
    if sys.argv[1] == "check":
        print("All checks passed. No order was placed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
