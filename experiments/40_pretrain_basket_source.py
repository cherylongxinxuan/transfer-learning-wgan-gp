"""
40: Basket Source Pretraining (Expansion 3: multi-stock pretrained source)

Pretrains TWO basket-source models, once each, reusing the exact same
pretraining hyperparameters as the existing single-source AAPL pretrain
(source_config.py: 15,000 iterations, batch 64) so results are directly
comparable to the study's existing baseline:

  basket_homogeneous: AAPL, MSFT, GOOGL, AMZN, NVDA (in-sector large-cap tech)
  basket_mixed:       AAPL, MSFT, GOOGL, AMZN, XOM  (NVDA swapped for an
                       out-of-sector control -- same basket SIZE as
                       basket_homogeneous, only composition differs, so any
                       difference between the two is attributable to swapping
                       in a dissimilar stock, not to basket size)

Both are pooled via WGANSimulator.train_multi_source() (naive pooling: every
ticker's sliding windows concatenated, one shared scaler fit on the pooled
set -- no architecture changes, no per-ticker conditioning input).

Run this ONCE; reuse artifacts for 41_finetune_from_basket.py.

Prerequisites:
- Run 00_prepare_data.py first (AAPL/META).
- Run 00_prepare_data.py --basket first (MSFT/GOOGL/AMZN/NVDA/XOM).
"""

import sys
import os
import gc
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import tl_config as tl_cfg
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_PRETRAIN_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

from experiments.configs import source_config as cfg
sys.modules['config'] = cfg

import tensorflow as tf
from experiments.utils.tl_trainer import TLTrainer

RAW_DIR = Path('data/raw/prices')
BASKET_DIR = RAW_DIR / 'basket'
BASKET_RUNS_DIR = Path('runs/basket_source')

BASKETS = {
    'basket_homogeneous': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA'],
    'basket_mixed':        ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'XOM'],
}


def _release_tf_memory() -> None:
    tf.keras.backend.clear_session()
    gc.collect()


def _price_path(ticker: str) -> Path:
    # AAPL already exists at the top-level raw-prices path (shared with the
    # rest of the study); the other basket tickers live under basket/.
    return RAW_DIR / f'{ticker}_1y.csv' if ticker == 'AAPL' else BASKET_DIR / f'{ticker}_1y.csv'


def pretrain_basket(basket_name: str, tickers: list) -> str:
    print(f"\n{'='*70}\nBASKET: {basket_name}  ({', '.join(tickers)})\n{'='*70}")

    trainer = TLTrainer(seed=tl_cfg.TL_PRETRAIN_SEED)
    source_data_list = []
    for ticker in tickers:
        path = _price_path(ticker)
        if not path.exists():
            raise FileNotFoundError(
                f"Basket ticker data not found: {path}\n"
                f"Run 00_prepare_data.py (for AAPL) and "
                f"00_prepare_data.py --basket (for the rest) first."
            )
        prices = trainer.load_price_data(str(path))
        print(f"  Loaded {ticker}: {len(prices)} price points")
        source_data_list.append(prices)

    artifact_dir = str(BASKET_RUNS_DIR / basket_name)
    os.makedirs(artifact_dir, exist_ok=True)

    trainer.pretrain_source_basket(
        source_data_list=source_data_list,
        artifact_dir=artifact_dir,
        run_name=basket_name,
        n_iterations=cfg.WGAN_N_ITERATIONS,
    )

    _release_tf_memory()
    return artifact_dir


def main():
    print("\n" + "="*70)
    print("40: BASKET SOURCE PRETRAINING (Expansion 3)")
    print("="*70)
    print(f"Iterations per basket: {cfg.WGAN_N_ITERATIONS}")

    for basket_name, tickers in BASKETS.items():
        pretrain_basket(basket_name, tickers)

    print("\n" + "="*70)
    print("✓ ALL BASKET PRETRAINING COMPLETE")
    print("="*70)
    print(f"\nArtifacts saved under: {BASKET_RUNS_DIR}")
    print("\nNext step: python experiments/41_finetune_from_basket.py")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--basket', type=str, default=None, choices=list(BASKETS.keys()),
        help="Pretrain only one basket (e.g. for a pilot) instead of both.",
    )
    args = parser.parse_args()

    if args.basket:
        print("\n" + "="*70)
        print(f"40: BASKET SOURCE PRETRAINING (Expansion 3) -- {args.basket} only")
        print("="*70)
        pretrain_basket(args.basket, BASKETS[args.basket])
        print(f"\n✓ {args.basket} pretraining complete.")
    else:
        main()
