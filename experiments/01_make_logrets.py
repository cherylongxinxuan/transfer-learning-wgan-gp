# experiments/01_make_logrets.py
"""
Convert saved price CSVs in data/raw/prices into log-returns CSVs in data/processed/logrets.

Input format:
  Date index + column 'price'

Output format:
  Date index + single column 'logret'

Example:
  python experiments/01_make_logrets.py

Outputs:
  data/processed/logrets/AAPL_1y_logrets.csv
  data/processed/logrets/META_1y_logrets.csv
  data/processed/logrets/META_9m_logrets.csv
  data/processed/logrets/META_6m_logrets.csv
  data/processed/logrets/META_3m_logrets.csv
  data/processed/logrets/META_holdout_logrets.csv
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw/prices")
OUT_DIR = Path("data/processed/logrets")


def prices_to_logrets(prices: pd.Series) -> pd.Series:
    """
    r_t = log(P_t) - log(P_{t-1})
    Returns aligned to the *current* date (same index as prices, first value NaN dropped).
    """
    p = prices.astype(float)
    r = np.log(p).diff()
    r = r.dropna()
    r.name = "logret"
    return r


def process_file(path: Path) -> Path:
    df = pd.read_csv(path, index_col=0, parse_dates=True)

    # handle accidental "Ticker" row or weird strings
    # keep only numeric rows by coercion
    if df.shape[1] != 1:
        raise ValueError(f"{path} should have exactly 1 column, got {df.columns.tolist()}")

    col = df.columns[0]
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    s.name = "price"

    r = prices_to_logrets(s)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{path.stem}_logrets.csv"
    r.to_frame().to_csv(out_path)

    print(f"[saved] {out_path} | rows={len(r)} | {r.index.min().date()} -> {r.index.max().date()}")
    return out_path


def main():
    if not RAW_DIR.exists():
        raise SystemExit(f"Raw dir not found: {RAW_DIR}. Run scripts/00_download_prices.py first.")

    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No price CSVs found in {RAW_DIR}.")

    for f in files:
        process_file(f)


if __name__ == "__main__":
    main()