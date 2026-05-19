# CITS4404 Group 2 — AI Trading Bots

Optimise a technical-analysis BTC trading bot using nature-inspired algorithms,
and compare against a single-state baseline. University project for CITS4404.

## Running

```bash
pip install -r requirements.txt
jupyter notebook main.ipynb
```

Then run all cells. The notebook is the one-stop shop — data loading,
optimisation, per-year evaluation, plots, summary tables. Sections 10–21
are deeper analyses (convergence, meta-parameter sensitivity, trade overlay,
algorithm ranking, per-year bars, fitness spread, filter-weight analysis,
head-to-head stress test, bounds experiment, pairwise significance tests,
dimensionality vs performance, and exploration-vs-exploitation breakdown).

Full run may take upwards of 60mins+

## What's in here

```
bot/
  filters.py       Convolution kernels: SMA, LMA, EMA, Gaussian, Hann
                   (the WMA building blocks)
  bot.py           Five bot designs:
                     generate_signals_simple    — 2-param SMA crossover
                     generate_signals           — 14-param composite WMA (EMA)
                     generate_signals_macd      — 21-param MACD-style triple composite
                     generate_signals_gaussian  — 14-param composite (Gaussian kernel)
                     generate_signals_4kernel   — 18-param composite (SMA+LMA+Gaussian+Hann)
                   Each design has matching BOUNDS_*, BOUNDS_*_DAILY, DEFAULT_PARAMS_*,
                   and get_components_*() helpers for plotting internals.

algorithms/
  pso.py           Particle Swarm Optimisation (Kennedy & Eberhart 1995)
  fa.py            Firefly Algorithm (Yang 2009)
  woa.py           Whale Optimisation Algorithm (Mirjalili & Lewis 2016)
  gwo.py           Grey Wolf Optimizer (Mirjalili et al. 2014)
  random_search.py Single-state uniform-sampling baseline

eval/
  eval.py          Backtest (3% fee, $1000 start), make_fitness, evaluate_per_year
  runner.py        run_one() / run_all() / summarise() — runs algos over seeds against
                   any bot; records include train score, per-year test fitness, trade count
  significance.py  Pairwise Wilcoxon signed-rank tests across algorithm seeds

preprocessing.py   load_hourly() / import_data() — data loading and train/test split
main.ipynb         Report-style notebook: 21 numbered sections, runs top to bottom
data/              Historical BTC OHLCV CSVs
```

## Experiment setup

- **Data**: hourly BTC/USD sourced from Binance, downloaded from [Kaggle](https://www.kaggle.com/datasets/zackyzac/bitcoin-dataset-hourly), 2017-08 → 2024-12 (64,375 hours).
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
- **Hand-tuned defaults** — each bot design ships with a `DEFAULT_PARAMS_*`
  vector (e.g. 1-day fast / 1-week slow SMA crossover) so we can ask how much
  the optimisation added over a reasonable manual pick.

## Spec

See `ProjectSpec.pdf` in the repo root for the full project specification.
