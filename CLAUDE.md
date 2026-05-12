## Project Overview
CITS4404 (AI and Adaptive Systems) group project. We build AI trading bots
for Bitcoin using nature-inspired optimisation algorithms. The bot uses
WMA-crossover technical-analysis signals. The optimisers tune the bot's
parameters to maximise profit on historical BTC data.

## Project Structure
```
bot/
  filters.py        SMA / LMA / EMA convolution kernels + pad/wma helpers
  bot.py            Two bot designs + default bounds + hand-tuned defaults
algorithms/
  pso.py            Particle Swarm Optimisation (Kennedy & Eberhart 1995)
  fa.py             Firefly Algorithm (Yang 2009)
  woa.py            Whale Optimisation Algorithm (Mirjalili & Lewis 2016)
  gwo.py            Grey Wolf Optimizer (Mirjalili et al. 2014)
  random_search.py  Single-state uniform-sampling baseline
eval/
  eval.py           Backtest, make_fitness, evaluate_per_year
  runner.py         run_one / run_all / summarise + buy_and_hold baseline
preprocessing.py    load_hourly() — train/test split on hourly CSV
data/               BTC OHLCV CSVs (hourly 2017-2024, plus per-year minute)
main.ipynb          Report-style notebook, 15 numbered sections
```

## Bot designs (in bot/bot.py)
- **Simple (2-D)**: `generate_signals_simple` — SMA(d_fast) × SMA(d_slow)
  crossover. `BOUNDS_SIMPLE`.
- **Composite (14-D)**: `generate_signals` — two composite signals (HIGH/LOW),
  each a weighted blend of SMA + LMA + EMA. Crossover between HIGH and LOW
  triggers buy/sell. `BOUNDS`. Parameter layout:
  `[w1,w2,w3, d1,d2,d3, alpha_high, w4,w5,w6, d4,d5,d6, alpha_low]`.

Note: the spec sketches a 21-D MACD-style variant (third EMA-of-difference
smoother). Not currently implemented — see "Potential extensions" below.

## Algorithm Interface (do not change)
All algorithms match:
  `fn(fitness, bounds, n_pop_kw, max_iter, seed, ...) -> (best_pos, best_score, history)`
(`n_pop_kw` is `n_particles` / `n_fireflies` / `n_whales` / `n_wolves` /
`n_evals` depending on algorithm — `eval/runner.py:_call_algo` dispatches.)

## Backtest contract
- $1000 USD starting cash, 0 BTC.
- Buy = all-cash → BTC at current price minus 3% fee. Sell = all-BTC → cash
  minus 3% fee. End-of-sequence forced liquidation at final price minus fee.
- Per-year evaluation: each test year is a fresh $1000 run, no cash carried
  between years (mitigates dependence on a single regime like the 2020-2021
  bull run).
- Train: pre-2020. Test: 2020 onwards. Spec says treat 2020 as the start of
  forward-test, don't peek.

## Constraints
- No external optimisation libraries (scipy.optimize, optuna, etc.).
- Bot and evaluator must be team-written (per spec "rules of engagement").
- Algorithm code may adapt published reference implementations *only* if
  acknowledged in the report and verbal deliverables.
- Window sizes are continuous in the optimiser, rounded to int inside
  `bot.py`. Weight lower bound is 0.01 (not 0) so the optimiser can't
  collapse a composite signal to zero.
- All results must be reproducible via the `seed` parameter.

## Spec coverage (cross-reference)
Implemented: WMA filters as convolutions, simple bot, composite bot,
crossover-as-sign-change, 3% fee backtest, per-year evaluation, pre-2020
train / 2020+ test split, $1000 start, buy-and-hold baseline, hand-tuned
default baseline, random-search single-state baseline, four population-based
algorithms, equal evaluation budget across algorithms, meta-parameter sweep
(pop × iter at fixed budget), hypothesis-space-size experiment (realistic vs
loose bounds).

Not yet implemented (see "Potential extensions"): 21-D MACD-style bot, free
("general") WMA filter where every kernel weight is its own parameter,
optimisation over bot *configuration* (which blocks/connections), multi-
timescale experiments (daily / minute data alongside hourly).

## Potential extensions (for additional contributions)
- **21-D MACD-style bot**: add a third composite signal that smooths the
  HIGH-LOW difference (EMA-of-difference-of-EMAs). Spec p.13 explicitly
  notes this as the natural 14→21-D step.
- **Free WMA filter**: a length-N WMA where every weight is a free parameter
  (subsumes SMA/LMA/EMA). Demonstrates the "expressiveness vs hypothesis-
  space-size" tradeoff the spec keeps flagging.
- **Risk-adjusted fitness**: Sharpe ratio / max-drawdown alongside terminal
  cash, to show whether the algos converge on a different solution when
  fitness rewards stability rather than raw return.
- **Statistical significance**: Mann-Whitney U or paired Wilcoxon across
  seeds to back the "X beats Y" claims in the report.
- **Cross-timescale**: re-run on daily and per-year minute data (already in
  `data/`) to show whether the ranking of algorithms is timescale-stable.

## External APIs
None. All data is local CSVs in `data/`. No live exchange calls.
