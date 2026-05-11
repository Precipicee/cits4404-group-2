# CITS4404 Group 2 — AI Trading Bots

Optimise a technical-analysis BTC trading bot using nature-inspired algorithms,
and compare against a single-state baseline. University project for CITS4404.

## Running

```bash
pip install -r requirements.txt
jupyter notebook main.ipynb
```

Then run all cells. The notebook is the one-stop shop — data loading,
optimisation, per-year evaluation, plots, summary tables. Sections 10–15
are deeper analyses (algorithm ranking, per-year bars, fitness spread,
composite-bot component weights, simple-vs-composite trade overlay, and
a realistic-vs-loose-bounds experiment). Full run takes ~45–55 minutes.

## What's in here

```
bot/
  filters.py       SMA / LMA / EMA convolution kernels (the WMA building blocks)
  bot.py           Two bot designs:
                     generate_signals_simple   — 2-param SMA crossover
                     generate_signals          — 14-param composite WMA crossover
                   plus the BOUNDS / BOUNDS_SIMPLE box constraints

algorithms/
  pso.py           Particle Swarm Optimisation (Kennedy & Eberhart 1995)
  fa.py            Firefly Algorithm (Yang 2009)
  woa.py           Whale Optimisation Algorithm (Mirjalili & Lewis 2016)
  gwo.py           Grey Wolf Optimizer (Mirjalili et al. 2014)
  random_search.py Single-state uniform-sampling baseline

eval/
  eval.py          Backtest (3% fee, $1000 start), make_fitness, evaluate_per_year
  runner.py        run_all() — runs every algo over multiple seeds against any bot

preprocessing.py   load_hourly() — train/test split on the BTC-2017:2024Hourly CSV
main.ipynb         Report-style notebook: 8 numbered sections, runs top to bottom
data/              Historical BTC OHLCV CSVs
```

## Experiment setup

- **Data**: hourly BTC/USD from Binance, 2017-08 → 2024-12 (64,375 hours).
- **Train / test split**: pre-2020 for optimisation, 2020-2024 for evaluation.
- **Per-year evaluation**: each test year is a fresh $1,000 backtest, no cash
  carried between years. Reduces dependence on any single regime (e.g. the
  2020-2021 bull run).
- **Equal budget**: all five algorithms get population = 20, iterations = 50
  ⇒ 1,020 fitness evaluations. Random Search uses 1,020 uniform samples to
  match. (FA does more evals because of its pairwise inner loop — flagged in
  the writeup.)
- **Three seeds** (0, 1, 2) per algorithm to capture run-to-run variance.

## Baselines

- **Buy-and-hold** — buy at the start of each year, sell at the end. Two
  round-trips of the 3% fee.
- **Random Search** — uniform sampling of the same parameter box, same total
  evaluation budget. Tests whether the population-based machinery is doing
  anything beyond "look in N random places."

## Spec

See `ProjectSpec.pdf` in the repo root for the full project specification.
