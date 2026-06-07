# A2M

This repository contains the source code for **A2M: Analyst-to-Manager Hierarchical Reinforcement Learning for Portfolio Management**.

A2M decomposes portfolio construction into two layers:

- **Analyst layer**: extracts temporal asset representations with TCN blocks and temporal attention, then produces an intent portfolio.
- **Manager layer**: models cross-asset synergy with graph convolution and spatial attention, then refines the intent portfolio into the final allocation.

The implementation uses long-only allocations with an explicit cash asset and a two-phase training procedure.

## Project Structure

```text
a2m/
|-- a2m/
|   |-- model/
|   |   |-- Analyst.py
|   |   `-- Manager.py
|   |-- environment/
|   |   `-- portfolio_env.py
|   |-- utils/
|   |-- agent_a2m.py
|   `-- run_a2m.py
|-- configs/
|   |-- hyper_a2m.json
|   `-- hyper_a2m_test.json
|-- scripts/
|-- tests/
|-- pyproject.toml
`-- README.md
```

The legacy development directory `src/`, local data, checkpoints, and generated outputs are excluded from version control by `.gitignore`.

## Installation

```bash
cd a2m
pip install -e .
```

## Data Layout

Place datasets under `data/<MARKET>/` or set `A2M_DATA_DIR` to another data root.

Expected files:

```text
data/
`-- DJIA/
    |-- stocks_data.npy
    |-- ror.npy
    `-- industry_classification.npy
```

The same layout is used for `HSI` and `CSI100`.

## Training

Quick smoke run:

```bash
python -m a2m.run_a2m configs/hyper_a2m_test.json
```

Full training:

```bash
python -m a2m.run_a2m configs/hyper_a2m.json
```

Outputs are written to `outputs/<MMDD>/<HH:MM:SS_tag>/` by default. You can override this with `A2M_OUTPUT_DIR` or the `output_dir` config key.

## Core Components

| Paper component | Implementation |
| --- | --- |
| Analyst layer | `a2m/model/Analyst.py` |
| Manager layer | `a2m/model/Manager.py` |
| Two-phase training | `a2m/agent_a2m.py` |
| Portfolio environment | `a2m/environment/portfolio_env.py` |
| Training entry point | `a2m/run_a2m.py` |

## Tests

```bash
pytest
```

The included tests validate the core model forward passes and portfolio shape constraints without requiring market data.
