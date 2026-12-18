"""The 2026-27 test games: list them and download their plays and trades (nothing else).

Run:  uv run python src/this_season.py --list        # build the game list only
      uv run python src/this_season.py --download    # list (if needed) + plays and trades

These games are the one-time test for the dynamic quoting rules (dynamic.py). Nothing here
runs a backtest, and nothing should read these games until dynamic.py's settings are locked.

Kalshi keeps markets and trades settled before its "historical cutoff" (Oct 18, 2026 when
this was written) under /historical/...; later ones are under /markets and /markets/trades.
The older scripts only read the historical endpoints, so this one reads both.
"""

import argparse
from pathlib import Path

import pandas as pd
import requests

import batch_compare as bc
import downloads
import lead_lag as ll
import live_prototype as lp

BASE = lp.g6.KALSHI_BASE
SEASON = ("2026-27", "Regular Season")
START = pd.Timestamp("2026-10-01")               # first Kalshi game date kept
GAMES_PATH = bc.PROCESSED / "games_2026_27.parquet"
FOLDER = bc.CACHE_DIR / "season_2026_27"          # per-game plays and trades (git-ignored)


def fetch_markets(endpoint: str, **extra) -> list[dict]:
    """Every KXNBAGAME market at BASE/endpoint (pages of 1000)."""
    markets, cursor = [], None
    while True:
        response = requests.get(f"{BASE}/{endpoint}", timeout=30, params={
            "series_ticker": "KXNBAGAME", "limit": 1000, "cursor": cursor, **extra})
        response.raise_for_status()
        page = response.json()
        markets += page["markets"]
        cursor = page.get("cursor")
        if not cursor or not page["markets"]:
            return markets


def trades_cutoff() -> pd.Timestamp:
    """Trades created before this are only under /historical/trades."""
    response = requests.get(f"{BASE}/historical/cutoff", timeout=30)
    response.raise_for_status()
    return pd.Timestamp(response.json()["trades_created_ts"])


def trades_url(start: pd.Timestamp, cutoff: pd.Timestamp) -> str:
    """Where a game's trades live: games starting before the cutoff are historical."""
    return ll.TRADES_URL if start < cutoff else f"{BASE}/markets/trades"


def build_game_list(refresh: bool = False) -> pd.DataFrame:
    """Settled Kalshi games since START matched to 2026-27 NBA results; Kalshi's settlement
    must agree with the result. Columns: date, away, home, ticker, game_id, season, home_won."""
    if GAMES_PATH.exists() and not refresh:
        return pd.read_parquet(GAMES_PATH)
    markets = fetch_markets("historical/markets") + fetch_markets("markets", status="settled")
    markets = list({m["ticker"]: m for m in markets}.values())  # a market can be in both
    events = bc.kalshi_events(markets)
    events = events[events["date"] >= START]
    nba = bc.fetch_nba_games([SEASON])
    games = events.merge(nba, on=["date", "away", "home"], how="inner", validate="one_to_one")
    agree = games["home_yes"] == games["home_won"].astype(bool)
    games = games[agree].drop(columns="home_yes").sort_values(["date", "game_id"]).reset_index(drop=True)
    print(f"Kalshi games since {START:%Y-%m-%d}: {len(events)}   matched to an NBA result: "
          f"{agree.size}   settlement disagrees: {(~agree).sum()}   kept: {len(games)}")
    GAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    games.to_parquet(GAMES_PATH)
    return games


def download(games: pd.DataFrame, folder: Path = FOLDER) -> pd.DataFrame:
    """Plays and trades for every game into folder, saved where lead_lag.load_game reads
    them. Returns the failed games."""
    cutoff = trades_cutoff()

    def load_one(row: dict, allowed: bool) -> pd.DataFrame:
        game_id, ticker = row["game_id"], row["ticker"]
        plays = downloads.cached(folder / f"{game_id}_plays.parquet",
                                 lambda: lp.load_plays(game_id), allowed=allowed)
        start, end = plays["time"].min() - ll.TRADE_PAD, plays["time"].max() + ll.TRADE_PAD
        url = trades_url(start, cutoff)
        trades = downloads.cached(
            folder / f"{game_id}_trades.parquet",
            lambda: ll.trades_to_frame(ll.fetch_trades(ticker, start, end, url), lp.ticker_is_home(ticker)),
            allowed=allowed)
        return pd.DataFrame({"game_id": [game_id], "plays": [len(plays)], "trades": [len(trades)]})

    _, failures = downloads.for_each_game(games, load_one)
    return failures


def run_unit_tests() -> None:
    cutoff = pd.Timestamp("2026-10-18T00:00:00Z")
    assert trades_url(pd.Timestamp("2026-10-17T23:00:00Z"), cutoff) == ll.TRADES_URL
    assert trades_url(pd.Timestamp("2026-10-25T23:00:00Z"), cutoff).endswith("/markets/trades")
    print("unit tests (this_season): all pass")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="build the game list only")
    parser.add_argument("--download", action="store_true", help="download plays and trades")
    parser.add_argument("--refresh", action="store_true", help="rebuild the game list")
    args = parser.parse_args()
    run_unit_tests()
    games = build_game_list(args.refresh)
    print(f"{len(games)} games, {games['date'].min():%Y-%m-%d} to {games['date'].max():%Y-%m-%d}")
    if args.download:
        failures = download(games)
        print(f"downloaded; {len(failures)} failed")
        if len(failures):
            print(failures.to_string(index=False))
            failures.to_csv(FOLDER / "failures.csv", index=False)


if __name__ == "__main__":
    main()
