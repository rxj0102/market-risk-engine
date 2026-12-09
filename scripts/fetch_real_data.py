"""Download daily adjusted closes for the ten ETFs of the sample panel from Yahoo Finance.

Writes data/real/etf_adj_close.csv and data/real/source.json (download date, range and the
SHA-256 of the CSV). The study in scripts/real_backtest.py reads only the committed CSV, so it
reruns without a network. Yahoo revises adjusted closes when dividends are restated, so a later
download can differ slightly; the hash says which file the committed results came from.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "real"
TICKERS = ["SPY", "QQQ", "IWM", "GLD", "TLT", "HYG", "EEM", "USO", "VNQ", "XLF"]
START, END = "2006-01-01", "2026-11-30"
URL = "https://query2.finance.yahoo.com/v8/finance/chart/{t}?period1={a}&period2={b}&interval=1d&events=div,split"


def epoch(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp())


def fetch(ticker: str) -> pd.Series:
    req = urllib.request.Request(
        URL.format(t=ticker, a=epoch(START), b=epoch(END) + 86_400),
        headers={"User-Agent": "Mozilla/5.0 (market-risk-engine research)"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        res = json.load(r)["chart"]["result"][0]
    idx = pd.to_datetime(res["timestamp"], unit="s").normalize()
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    return pd.Series(adj, index=idx, name=ticker, dtype=float)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cols = []
    for t in TICKERS:
        cols.append(fetch(t))
        time.sleep(1.0)
    px = pd.concat(cols, axis=1).sort_index()
    px = px[~px.index.duplicated(keep="last")].loc[START:END]
    px.index.name = "date"
    path = OUT / "etf_adj_close.csv"
    px.to_csv(path, float_format="%.6f")
    meta = {
        "source": "Yahoo Finance chart API, adjusted close",
        "downloaded": dt.date.today().isoformat(),
        "start": str(px.index.min().date()),
        "end": str(px.index.max().date()),
        "tickers": TICKERS,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (OUT / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
