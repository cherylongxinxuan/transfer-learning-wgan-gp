"""
00: Data Preparation

Downloads daily adjusted close prices via yfinance and converts them to log-returns.

Steps:
  1. Download prices for all tickers/windows to data/raw/prices/
  2. Compute log-returns and save to data/processed/logrets/

Outputs:
  data/raw/prices/AAPL_1y.csv, META_1y.csv, META_9m.csv, META_6m.csv,
  META_3m.csv, META_holdout.csv
  data/processed/logrets/*.csv
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError as e:
    raise SystemExit("Missing dependency: yfinance. Install with: pip install yfinance") from e

sys.path.append(str(Path(__file__).parent.parent))
from experiments.configs.episodes import EPISODES, get_episode, episode_price_path


RAW_DIR = Path("data/raw/prices")
LOGRETS_DIR = Path("data/processed/logrets")


# ─────────────────────────────────────────────
# Price downloading
# ─────────────────────────────────────────────

def _extract_close(df: pd.DataFrame, ticker: str) -> pd.Series:
    if df is None or df.empty:
        raise ValueError(f"Empty dataframe returned for {ticker}")

    if isinstance(df.columns, pd.MultiIndex):
        for field in ["Adj Close", "Close"]:
            if (field, ticker) in df.columns:
                s = df[(field, ticker)].copy()
                s.name = "price"
                return s
        for field in ["Adj Close", "Close"]:
            matches = [c for c in df.columns if c[0] == field and c[1] == ticker]
            if matches:
                s = df[matches[0]].copy()
                s.name = "price"
                return s
        raise ValueError(f"Could not find Close/Adj Close for {ticker} in MultiIndex columns: {df.columns}")

    for col in ["Adj Close", "Close"]:
        if col in df.columns:
            s = df[col].copy()
            s.name = "price"
            return s

    raise ValueError(f"Could not find Close/Adj Close in columns: {df.columns}")


def download_window(ticker: str, start: str, end: str, out_path: Path) -> None:
    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        progress=False,
        group_by="column",
    )
    s = _extract_close(df, ticker).dropna()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_csv(out_path)
    print(f"[saved] {out_path} | rows={len(s)} | {s.index.min().date()} -> {s.index.max().date()}")


def download_all():
    """Download all price windows (fixed date ranges for reproducibility)."""

    SOURCE = "AAPL"
    TARGET = "META"

    END = "2023-01-01"
    SPLIT = "2022-10-01"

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
        (TARGET, SPLIT, END, RAW_DIR / f"{TARGET}_holdout.csv"),
    ]

    print("\n" + "="*60)
    print("STEP 1: DOWNLOADING PRICES")
    print("="*60 + "\n")

    for ticker, start, end, out_path in jobs:
        download_window(ticker, start, end, out_path)

    print(f"\n✓ All prices saved to: {RAW_DIR}\n")


def download_episode(episode) -> None:
    """Download all price windows for one Expansion-1 episode (see
    experiments/configs/episodes.py). Episode 0 is the original study and
    should use download_all() instead, not this function -- calling this
    for episode 0 would still work but is redundant with existing data.

    Downloads exactly the same 6 windows as download_all() (source 1y,
    target 1y/9m/6m/3m, target holdout), just anchored at the episode's
    dates and written to the episode's namespaced path
    (data/raw/prices/episode_{id}_{slug}/...) instead of the flat
    data/raw/prices/ used by the original study.
    """
    src, tgt = episode.source_asset, episode.target_asset

    # 9m/6m start dates aren't part of the Episode dataclass (Expansion 1
    # only needs 1y/3m), but keep them derivable for parity with
    # download_all() in case a future expansion wants them.
    def _months_before(date_str: str, months: int) -> str:
        y, m, d = (int(x) for x in date_str.split('-'))
        m -= months
        while m <= 0:
            m += 12
            y -= 1
        return f"{y:04d}-{m:02d}-{d:02d}"

    jobs = [
        (src, episode.source_start, episode.split, Path(episode_price_path(episode, src, '1y'))),
        (tgt, episode.target_1y_start, episode.split, Path(episode_price_path(episode, tgt, '1y'))),
        (tgt, _months_before(episode.split, 9), episode.split, Path(episode_price_path(episode, tgt, '9m'))),
        (tgt, _months_before(episode.split, 6), episode.split, Path(episode_price_path(episode, tgt, '6m'))),
        (tgt, episode.target_3m_start, episode.split, Path(episode_price_path(episode, tgt, '3m'))),
        (tgt, episode.split, episode.holdout_end, Path(episode_price_path(episode, tgt, 'holdout'))),
    ]

    print("\n" + "="*60)
    print(f"DOWNLOADING PRICES: Episode {episode.id} ({episode.label})")
    print("="*60 + "\n")

    for ticker, start, end, out_path in jobs:
        download_window(ticker, start, end, out_path)

    print(f"\n✓ Episode {episode.id} prices saved to: {out_path.parent}\n")


# ─────────────────────────────────────────────
# Log-return conversion
# ─────────────────────────────────────────────

def prices_to_logrets(prices: pd.Series) -> pd.Series:
    p = prices.astype(float)
    r = np.log(p).diff().dropna()
    r.name = "logret"
    return r


def process_file(path: Path) -> None:
    df = pd.read_csv(path, index_col=0, parse_dates=True)

    if df.shape[1] != 1:
        raise ValueError(f"{path} should have exactly 1 column, got {df.columns.tolist()}")

    s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
    s.name = "price"

    r = prices_to_logrets(s)

    LOGRETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LOGRETS_DIR / f"{path.stem}_logrets.csv"
    r.to_frame().to_csv(out_path)

    print(f"[saved] {out_path} | rows={len(r)} | {r.index.min().date()} -> {r.index.max().date()}")


def compute_logrets():
    """Convert all downloaded price CSVs to log-returns."""

    if not RAW_DIR.exists():
        raise SystemExit(f"Raw price dir not found: {RAW_DIR}. Run this script first.")

    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No price CSVs found in {RAW_DIR}.")

    print("\n" + "="*60)
    print("STEP 2: COMPUTING LOG-RETURNS")
    print("="*60 + "\n")

    for f in files:
        process_file(f)

    print(f"\n✓ All log-returns saved to: {LOGRETS_DIR}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episode", type=int, default=None,
        help=(
            "Download one Expansion-1 episode by id (see "
            "experiments/configs/episodes.py) instead of the original "
            "study window. Omit to keep the default behaviour (episode 0, "
            "downloaded via download_all() + compute_logrets(), unchanged)."
        ),
    )
    args = parser.parse_args()

    if args.episode is None:
        download_all()
        compute_logrets()
    elif args.episode == 0:
        print("Episode 0 is the original study window — already downloaded "
              "via download_all(). Re-running that instead of a namespaced "
              "episode download.")
        download_all()
        compute_logrets()
    else:
        episode = get_episode(args.episode)
        download_episode(episode)
        print(f"\nNote: log-return conversion is skipped for namespaced episodes "
              f"(the trainer recomputes log-returns from raw prices directly; "
              f"see src/environments.py::WGANSimulator.train()).")

    print("="*60)
    print("DATA PREPARATION COMPLETE")
    print("="*60)
    print("\nNext step: python experiments/01_pretrain_source.py")


if __name__ == "__main__":
    main()
