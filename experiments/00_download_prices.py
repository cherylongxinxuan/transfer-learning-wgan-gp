# scripts/00_download_prices.py
"""
Download *past* daily adjusted close prices via yfinance and save to data/raw/prices.

This script:
- Uses FIXED date ranges (not "now") so runs are reproducible.
- Saves one CSV per (ticker, window) with a clean schema: Date index + 1 column: price
- Handles yfinance's occasional MultiIndex columns.

Example:
  python scripts/00_download_prices.py

Output:
  data/raw/prices/AAPL_1y.csv
  data/raw/prices/META_1y.csv
  data/raw/prices/META_9m.csv
  data/raw/prices/META_6m.csv
  data/raw/prices/META_3m.csv
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd

try:
    import yfinance as yf
except ImportError as e:
    raise SystemExit("Missing dependency: yfinance. Install with: pip install yfinance") from e


RAW_DIR = Path("data/raw/prices")


def _extract_close(df: pd.DataFrame, ticker: str) -> pd.Series:
    """
    yfinance can return:
      - single-index columns: ['Open','High','Low','Close','Adj Close','Volume']
      - multi-index columns: (PriceField, Ticker)
      - sometimes 'Adj Close' missing, so fallback to 'Close'
    Return a Series indexed by Date.
    """
    if df is None or df.empty:
        raise ValueError(f"Empty dataframe returned for {ticker}")

    # If MultiIndex columns (field, ticker)
    if isinstance(df.columns, pd.MultiIndex):
        # Prefer Adj Close then Close
        for field in ["Adj Close", "Close"]:
            if (field, ticker) in df.columns:
                s = df[(field, ticker)].copy()
                s.name = "price"
                return s

        # Some yfinance versions use "Adj Close" under different label ordering
        # Try to find a column where first level is field
        for field in ["Adj Close", "Close"]:
            matches = [c for c in df.columns if c[0] == field and c[1] == ticker]
            if matches:
                s = df[matches[0]].copy()
                s.name = "price"
                return s

        raise ValueError(f"Could not find Close/Adj Close for {ticker} in MultiIndex columns: {df.columns}")

    # Single index columns
    for col in ["Adj Close", "Close"]:
        if col in df.columns:
            s = df[col].copy()
            s.name = "price"
            return s

    raise ValueError(f"Could not find Close/Adj Close in columns: {df.columns}")


def download_window(ticker: str, start: str, end: str, out_path: Path) -> None:
    """
    Download daily prices for [start, end) (end date exclusive in yfinance).
    Writes CSV with Date index and single column 'price'.
    """
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,   # keep Adj Close if available
        progress=False,
        group_by="column",
    )

    s = _extract_close(df, ticker)
    s = s.dropna()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_csv(out_path)
    print(f"[saved] {out_path} | rows={len(s)} | {s.index.min().date()} -> {s.index.max().date()}")


def main():
    """
    Choose a period in the PAST (not now). Adjust dates here once, then don't touch.
    - Source: AAPL 1y
    - Target: META with 1y / 9m / 6m / 3m windows ending at same end date
    """
    SOURCE = "AAPL"
    TARGET = "META"

    # Fixed end date for all windows (end is exclusive in yfinance)
    # Pick a stable past cut (example: end of 2022). You can change once and keep it fixed.
    END = "2023-01-01"
    SPLIT = "2022-10-01" # everything before this is training/finetune, after is holdout

    # Windows (start dates)
    AAPL_1Y_START = "2021-10-01"   
    META_1Y_START = "2021-10-01"
    META_9M_START = "2022-01-01"
    META_6M_START = "2022-04-01"
    META_3M_START = "2022-07-01"
    

    jobs = [
        (SOURCE, AAPL_1Y_START, SPLIT, RAW_DIR / f"{SOURCE}_1y.csv"),
        (TARGET, META_1Y_START, SPLIT, RAW_DIR / f"{TARGET}_1y.csv"),
        (TARGET, META_9M_START, SPLIT, RAW_DIR / f"{TARGET}_9m.csv"),
        (TARGET, META_6M_START, SPLIT, RAW_DIR / f"{TARGET}_6m.csv"),
        (TARGET, META_3M_START, SPLIT, RAW_DIR / f"{TARGET}_3m.csv"),
        
        # target holdout (starts after fine-tune)
        (TARGET, SPLIT, END, RAW_DIR / f"{TARGET}_holdout.csv"),
    ]

    for ticker, start, end, out_path in jobs:
        download_window(ticker, start, end, out_path)


if __name__ == "__main__":
    main()