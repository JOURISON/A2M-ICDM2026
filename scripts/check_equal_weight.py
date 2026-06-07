import argparse
import os
from pathlib import Path

import numpy as np
from typing import Optional


def load_returns(market: str) -> np.ndarray:
    """Load rate-of-return matrix for the specified market."""
    data_dir = Path(__file__).resolve().parents[1] / 'data' / market
    ror_path = data_dir / 'ror.npy'
    if not ror_path.exists():
        raise FileNotFoundError(f"Cannot find returns file: {ror_path}")
    return np.load(ror_path)


def compute_equal_weight_wealth(ror: np.ndarray,
                                trade_len: int,
                                start_idx: int,
                                tc_rate: float = 0.0,
                                num_assets: Optional[int] = None) -> dict:
    """Simulate equal-weight monthly (trade_len) rebalancing."""
    if num_assets is not None:
        if num_assets > ror.shape[0]:
            raise ValueError(f"num_assets {num_assets} exceeds available {ror.shape[0]}")
        ror = ror[:num_assets]

    w = np.ones(ror.shape[0]) / ror.shape[0]
    wealth = 1.0
    history = []
    steps = 0

    cursor = start_idx
    end = ror.shape[1] - trade_len - 1

    while cursor < end:
        period_ret = np.prod(1 + ror[:, cursor + 1: cursor + 1 + trade_len], axis=1)
        gross = float(period_ret @ w)
        tc_cost = tc_rate * np.sum(np.abs(w - w))  # zero but kept for completeness
        net = gross * (1 - tc_cost)
        wealth *= net
        history.append(wealth)
        cursor += trade_len
        steps += 1

    return {
        'final_wealth': wealth,
        'num_steps': steps,
        'curve': np.array(history, dtype=np.float64)
    }


def main():
    parser = argparse.ArgumentParser(description="Validate equal-weight cumulative wealth on A2M datasets")
    parser.add_argument('--market', choices=['DJIA', 'HSI', 'CSI100'], default='DJIA')
    parser.add_argument('--trade-len', type=int, default=21, help='Rebalancing period length')
    parser.add_argument('--window-len', type=int, default=13, help='Window length (for deriving start idx)')
    parser.add_argument('--start-idx', type=int, default=None,
                        help='Custom start index. Overrides --use-full-test and default splits')
    parser.add_argument('--use-full-test', action='store_true',
                        help='Match use_full_data_for_test=True (start = 5*(window_len+1)-1)')
    parser.add_argument('--num-assets', type=int, default=None,
                        help='Limit to the first N assets when computing returns')
    parser.add_argument('--tc-rate', type=float, default=0.0, help='Transaction cost rate (for completeness)')

    args = parser.parse_args()

    ror = load_returns(args.market)

    if args.start_idx is not None:
        start_idx = args.start_idx
    elif args.use_full_test:
        start_idx = 5 * (args.window_len + 1) - 1
    else:
        # default to 80% split, consistent with main training
        start_idx = int(ror.shape[1] * 0.8)

    result = compute_equal_weight_wealth(
        ror=ror,
        trade_len=args.trade_len,
        start_idx=start_idx,
        tc_rate=args.tc_rate,
        num_assets=args.num_assets
    )

    print(f"Market: {args.market}")
    print(f"Assets used: {args.num_assets or ror.shape[0]}")
    print(f"trade_len: {args.trade_len}, start_idx: {start_idx}, steps: {result['num_steps']}")
    print(f"Final wealth (equal weight): {result['final_wealth']:.6f}")


if __name__ == '__main__':
    main()
