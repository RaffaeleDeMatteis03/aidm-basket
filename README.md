# Shoot or Wait? Optimal stopping in a basketball possession

Final project for *Artificial Intelligence and Decision Making* (A.Y. 2026/27),
Group 12: **Raffaele De Matteis** and **Michele Ravaioli**.

At every moment of a basketball possession, the player with the ball can take
the shot that is available now, or keep the ball and look for a better one
before the 24-second shot clock runs out. We model this as a **finite-horizon
optimal stopping problem** and solve it with the **Bellman equation**, on NBA
tracking data from the 2015-16 season (SportVU: positions of the ten players and
the ball, 25 times per second).

- **Reward of stopping (shooting):** the expected points of a shot, R(s),
  predicted by a random forest from the positions of the players. It predicts
  five outcomes: miss with a defensive rebound, miss with an offensive rebound,
  make, make plus foul, and foul without a make. It also uses the shooter's
  skill and how long he has held the ball.
- **Dynamics of waiting:** an empirical Markov chain over *cells*. A cell is a
  pair (situation on the court, seconds left); the situations come from k-means
  with k = 12.
- **Solution:** backward induction from the end of the shot clock. This gives a
  shooting threshold C for every cell: **shoot if R(s) ≥ C**.

**Main results** (100 games, 21,351 possessions, one state per second):

- The optimal threshold falls from **1.17** expected points with a full clock to
  **0.93** in the last second.
- Letting the threshold depend on the clock and on the situation is worth
  **0.015** points per possession over the best fixed threshold. The estimated
  gain over the players' own decisions, **0.125**, is an upper bound.
- On the points actually scored, the advice separates the states where shooting
  paid from those where it did not: difference in differences **+0.21**
  [0.17; 0.25]. The exception is the one state in five whose margin lies within
  the noise of the model.

**Deliverables:**

| | File |
|---|---|
| Report (short version, the one to read first) | [`report/report.pdf`](report/report.pdf) |
| Technical report (every step, check and experiment in detail) | [`report/technical_report.pdf`](report/technical_report.pdf) |
| Slides (PowerPoint, with animations) | [`report/Shoot or Wait.pptx`](report/Shoot%20or%20Wait.pptx) |
| Interactive tool | `Shoot or Wait.bat` (Windows) or `python src/tool_app.py`; see [The interactive tool](#the-interactive-tool) |

---

## Contents

1. [Requirements](#requirements)
2. [Installation](#installation)
3. [Data](#data)
4. [Reproducing the results](#reproducing-the-results)
5. [The interactive tool](#the-interactive-tool)
6. [Repository map](#repository-map)
7. [What is not in the repository](#what-is-not-in-the-repository)
8. [Notes](#notes)

---

## Requirements

- **Python 3.13**, with the exact package versions in `requirements.txt`.
- **About 12 GB of free disk space** for the raw data (the tracking of 100
  games is about 10 GB once unpacked).
- **16 GB of RAM**: the dataset is built with 2 parallel processes (`--jobs 2`);
  with less RAM, use `--jobs 1`.
- Internet access for the download step (and, optionally, for the
  recent-season players of the tool).

Every result in the reports was produced on a Windows laptop (Intel Core i5,
16 GB of RAM). The commands below are written for the Windows
Command Prompt. On macOS or Linux, replace `\` with `/` in paths, `copy` with
`cp` and `move` with `mv`.

## Installation

```bat
git clone https://github.com/RaffaeleDeMatteis03/aidm-basket.git
cd aidm-basket
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.
**Every command in this README is run from the `aidm-basket` folder, with the
environment active**: the scripts use paths relative to that folder.

## Data

Three sources. None of the data is in the repository (see
[What is not in the repository](#what-is-not-in-the-repository)).

| What | Source | How to get it | Where it goes |
|---|---|---|---|
| Tracking (SportVU), 2015-16 | [`linouk23/NBA-Player-Movements`](https://github.com/linouk23/NBA-Player-Movements), a public mirror, not an official NBA release | `src/download_data.py` (automatic) | `data/raw/tracking/` (and `data/raw/archives/`) |
| Play-by-play, 2015-16 | [`sumitrodatta/nba-alt-awards`](https://github.com/sumitrodatta/nba-alt-awards), file `2015-16_pbp.csv` | `src/download_data.py` (automatic) | `data/raw/pbp/2015-16_pbp.csv` |
| Height, weight, age and season rates of every player | Kaggle, [*NBA Players*](https://www.kaggle.com/datasets/justinas/nba-players-data), file `all_seasons.csv` | **by hand**: download it from Kaggle (free account) | `data/raw/external/all_seasons.csv` |

**The sample of games.** `download_data.py` takes the games in a random order
fixed by `--seed 0` and checks each one (`src/check_game.py`). It sets a game
aside, and moves on to the next one in the same order, when:

- the log cannot be read;
- a period is missing;
- the tracking covers less than 85% of the game;
- the shot clock is missing in more than 10% of the frames;
- the game is not in the play-by-play.

With seed 0, 111 games were checked to collect the 100 usable ones. Their list
is in `data/raw/games_used.csv`, the only data file kept in the repository, so
that the sample can be compared after a new download.

## Reproducing the results

The steps must run in this order: each one reads the files written by the
previous ones. Each script prints a summary, which we save as a `.txt` file in
`results/` (the `>` at the end of each command). The scripts' comments and
printed summaries are in Italian; the reports are in English.

Times are those of our laptop. Steps without a time take a few minutes or
less.

### 0. Tests (no data needed)

```bat
python tests/test_pipeline.py
python src/bellman.py > results/phase3/bellman_test.txt
```

- `test_pipeline.py` builds synthetic games in the exact raw format, with a
  known ground truth, and runs the data pipeline on them. Seven checks, each
  printing a line that ends in `passed`.
- `bellman.py` runs eight tests of the backward-induction solver. One of them
  compares the solver with a closed-form solution (experiment E1 of the
  report).

### 1. Dataset: tracking + play-by-play → one state per second

```bat
python src/download_data.py --n-games 100 --seed 0
python src/build_dataset.py --tracking-dir data/raw/tracking --pbp data/raw/pbp/2015-16_pbp.csv --out data/processed --jobs 2
python src/check_oreb.py > results/phase2/check_oreb.txt
python src/inspect_phase2.py > results/phase2/inspect.txt
```

`build_dataset.py` writes `data/processed/states.csv` (one row per possession
and second), `chances.csv` (one row per possession) and `qc.json`. Read
`qc.json` first: it says how many play-by-play events were matched to the
tracking, and why the others were dropped. The two checks change nothing; they
print controls on the offensive-rebound columns and on the data used by the
shot model.

Expected size: 21,351 possessions ("chances"), 227,357 states, 15,736 shots.

### 2. Player information

Before this step, put the Kaggle file in `data/raw/external/all_seasons.csv`.

```bat
python src/inspect_players.py > results/players/inspect_players.txt
python src/player_stats.py > results/players/player_stats.txt
python src/player_skill.py > results/players/player_skill.txt
python src/player_roles.py > results/players/player_roles.txt
python src/touch_time.py > results/players/touch_time.txt
python src/check_touch.py > results/players/check_touch.txt
```

These scripts compute, for every player:

- season statistics from the play-by-play of all 1,230 games;
- shooting skill by zone (at the rim, other twos, threes), shrunk towards the
  league mean and computed *without* the game being evaluated;
- the "hyper-roles" (k-means on player statistics, descriptive only).

They also compute, for every state, the seconds the ball-handler has held the
ball.

### 3. Shot model and value of the shot R(s)

```bat
python src/oreb_value.py > results/phase2/oreb_value.txt
```

This is the value of an offensive rebound, V_oreb = 1.04 points, written in
`results/phase2/oreb_value.json`. Every later step needs it.

**Baseline without player information (model M0, 15 features).** The reports
use it as a reference. The last command keeps its values of R under a
different name, because the final model writes the same file:

```bat
python src/tune_shot_model.py --players none > results/phase2/tuning.txt
python src/shot_model.py --players none > results/phase2/fase2.txt
python src/shot_model.py --players none --no-reb-features > results/phase2/fase2_noreb.txt
python src/shot_model.py --players none --context > results/phase2/fase2_context.txt
python src/score_states.py --players none > results/phase2/fase2_states.txt
move data\processed\states_scored.csv data\processed\states_scored_M0.csv
```

**Final model (M2, 17 features: the 15 above plus shooter's skill and seconds
with the ball):**

```bat
python src/player_ablation.py > results/players/ablation.txt
python src/tune_shot_model.py --players skill,touch > results/players/tuning_M2.txt
python src/shot_model.py > results/players/fase2_M2.txt
copy results\phase2\reliability_pl-skill-touch.png report\reliability.png
python src/score_states.py > results/players/states_M2.txt
python src/score_states.py --forest 10 5 > results/blockB/score_rf10_5.txt
```

- Each `tune_shot_model.py` run takes 20–40 minutes. It is only needed to
  reproduce the choice of the hyperparameters: the final values are written in
  `src/shot_model.py`.
- `player_ablation.py` compares the models M0–M4, adding one block of player
  information at a time.
- `score_states.py` gives every state its value R(s), with cross-fitting by
  game: the states of each group of 20 games are scored by a model trained on
  the other 80.
- The last command scores the states with a second forest, the one with the
  best log-loss (10/5). Experiment E6 uses it as an alternative "judge".

### 4. Decision model: cells, Bellman, optimal policy

```bat
python src/pf_value.py > results/phase3/pf_value.txt
python src/build_mdp.py --scan > results/phase3/build_scan.txt
python src/build_mdp.py --k 12 > results/phase3/build_k12.txt
python src/shot_propensity.py > results/phase3/propensity.txt
python src/solve_mdp.py --k 12 --min-prop 0.05 > results/phase3/solve_k12_p5.txt
python src/solve_mdp.py --k 12 --prop-sweep > results/phase3/solve_k12_sweep.txt
python src/report_figures.py
```

In order:

- **`pf_value.py`**: the value of a personal foul, an absorbing state of the
  chain.
- **`build_mdp.py`**: builds the k-means situations (`--scan` compares the
  values of k) and the chain of cells.
- **`shot_propensity.py`**: the propensity model ("would a player shoot
  here?"), used as a constraint. The optimal policy may only shoot where the
  propensity is at least 5%.
- **`solve_mdp.py`**: solves the Bellman equation and compares four policies
  (optimal, observed, myopic, best fixed threshold) with cross-validation by
  game and a bootstrap over games. With `--prop-sweep` it repeats the
  comparison for several minimum propensities. Times: about 1.5 minutes, and
  about 10 with `--prop-sweep`.
- **`report_figures.py`**: writes `report/fig_court.png`,
  `fig_threshold.png` and `fig_sweep.png`.

### 5. Experiments

```bat
python src/real_outcomes.py > results/blockB/real_outcomes.txt
python src/shot_models_decisions.py > results/blockB/shot_models_decisions.txt
python src/cells_sensitivity.py > results/blockB/cells_sensitivity.txt
python src/cells_sensitivity.py --part roles > results/blockB/cells_sensitivity_roles.txt
python src/players_waiting.py > results/blockB/players_waiting.txt
python src/players_waiting.py --set skill > results/blockB/players_waiting_skill.txt
python src/players_waiting.py --set skill_all > results/blockB/players_waiting_skill_all.txt
python src/skill_threshold.py > results/blockB/skill_threshold.txt
python src/shot_propensity.py --compare-roles > results/blockB/propensity_roles.txt
python src/shot_propensity.py --compare-lineups > results/blockB/propensity_lineups.txt
python src/shot_propensity.py --compare-skill > results/blockB/propensity_skill.txt
python src/foul_check.py > results/blockB/foul_check.txt
python src/early_clock.py > results/blockB/early_clock.txt
python src/borderline.py > results/blockC/borderline.txt
```

| Script | What it answers (section of the reports) |
|---|---|
| `real_outcomes.py` | Does the advice hold on the points **actually** scored? 2×2 table (advice × player's choice), difference in differences, calibration of R and C (E6, first judge) |
| `shot_models_decisions.py` | Does the best predictor give the best decisions? Each shot model's policy judged by the other models' R (E6, second judge) |
| `cells_sensitivity.py` | How do k, the smoothing α and the k-means features change the cells? Choice of the cells by a measured criterion (E7, about 24 min; `--part roles`: about 7 min) |
| `players_waiting.py`, `skill_threshold.py` | Do the players on the court add information to the value of waiting, or to the threshold? Tested and not adopted (E7, appendices D and E) |
| `shot_propensity.py --compare-*` | Do roles, line-ups or shooting skill improve the propensity model? (E3; these runs do not overwrite `propensity.csv`) |
| `foul_check.py` | Do shooting fouls, measured at the whistle and not at the release, inflate R? (E2) |
| `early_clock.py` | Early in the clock the model says "shoot" and the player waits: what really happens? (discussion, "seven seconds or less") |
| `borderline.py` | How many decisions lie within the noise of the model, how much they are worth, and the shot with the defender on the shooter (E8). Also writes `report/fig_borderline.png` |

Two figures of the technical report are renamed and restyled versions of
plots written here. `report/fig_real_calibration.png` shows the same data as
`results/blockB/real_calibration.png`. `report/fig_models_policies.png` shows
the same data as `results/blockB/models_thresholds.png`.

**Optional check (not in the reports):** what changes in the decisions when
the final shot model replaces M0.

```bat
python src/solve_mdp.py --k 12 --R M0 --min-prop 0.05 > results/blockB/solve_k12_M0_p5.txt
python src/solve_mdp.py --k 12 --R M0 --prop-sweep > results/blockB/solve_k12_M0_sweep.txt
python src/compare_R.py > results/blockB/compare_M0_M2.txt
```

### 6. The tool's model, its examples and the cluster figures

```bat
python src/tool_model.py build > results/tool/build.txt
python src/tool_model.py demo > results/tool/demo.txt
python src/tool_sim.py build > results/tool/sim_build.txt
python src/tool_online.py --season 2025-26 > results/tool/online_2025-26.txt
python src/cluster_gallery.py
```

- **`tool_model.py build`** retrains the shot model and the propensity model
  on all 100 games. The numbers in the reports are always the cross-validated
  ones; the tool needs a single model that can evaluate new situations. It
  saves them, with the cells, thresholds and transitions, in
  `results/tool/tool_model.joblib` (30 MB).
- **`tool_model.py demo`** checks the tool against the chain. It also writes
  `results/tool/examples.json`: the examples shown in the app, including one
  typical moment per cluster.
- **`tool_sim.py build`** prepares the simulation of a possession
  (`results/tool/sim_cells.joblib`).
- **`tool_online.py`** (optional, needs Internet) downloads the shooting
  percentages of a recent season from stats.nba.com.
- **`cluster_gallery.py`** draws `report/fig_clusters_front.png` and
  `fig_clusters_back.png`.

### 7. Reports

The reports are compiled with `pdflatex` from the `report/` folder. Run it
three times per report, so that the table of contents and the
cross-references settle. The figures they need are already there.

```bat
cd report
pdflatex report.tex
pdflatex report.tex
pdflatex report.tex
pdflatex technical_report.tex
pdflatex technical_report.tex
pdflatex technical_report.tex
cd ..
```

`report/fig_tool.png` is a screenshot of the app, not the output of a script.

## The interactive tool

"Shoot or Wait?" is a small local web app (Flask). The random forest runs on
the computer, not in the page.

- **Start it:** double-click `Shoot or Wait.bat` (Windows), or run
  `python src/tool_app.py`. The browser opens at `http://127.0.0.1:5000`.
- **Stop it:** close the black window (or press Ctrl+C).
- **It needs** `results/tool/tool_model.joblib` and
  `results/tool/sim_cells.joblib`. These are not in the repository: build them
  with step 6, after steps 1–4.

What you can do with it:

- drag the ten players and the ball, and change the shot clock;
- choose the players (2015-16 season, or a recent season if downloaded);
- read the value of the shot R, the value of waiting C, the advice and the
  probabilities of the five outcomes;
- see a map of R over the half court;
- play the possession out (a Monte Carlo simulation, a consistency check of the
  model);
- load real examples, including one typical moment per cluster.

The app labels the clusters with names (for example "close to the basket").
These names belong to the numbering of `results/phase3/kmeans_k12.joblib`,
which is kept in the repository. A new k-means run (step 4) uses a fixed seed
and, with the same package versions, gives the same clusters. With other
versions the numbering may change, and the names in `src/tool_app.py` and in
the cluster figures would need to be updated.

## Repository map

```
aidm-basket/
├── README.md               this file
├── requirements.txt        packages and exact versions
├── .gitignore              what is not versioned (see below)
├── Shoot or Wait.bat       starts the interactive tool on Windows
├── src/                    all the code (one script per step, see the table below)
├── tests/                  synthetic games and checks of the data pipeline
├── data/                   raw and processed data: not versioned, except the game list
├── results/                every number and plot of the reports, by step
├── report/                 reports (LaTeX + PDF), their figures, the slides
└── notebooks/              empty (the analysis is in the scripts)
```

### `src/`: code

| File | Step | What it does |
|---|---|---|
| `download_data.py` | 1 | reproducible sample of 100 usable games + play-by-play |
| `check_game.py` | 1 | quality check of one tracking log (used by `download_data.py`) |
| `sportvu.py` | 1 | reads and cleans the tracking logs (one timeline per game, live frames only) |
| `pbp.py` | 1 | play-by-play: the events that end a possession, fouls, free throws |
| `features.py` | 1 | features of one frame, from the offence's point of view (court mirrored) |
| `build_dataset.py` | 1 | the data pipeline: possessions sampled once per second |
| `check_oreb.py`, `inspect_phase2.py` | 1 | read-only checks of the dataset |
| `inspect_players.py` | 2 | checks on the player data; links tracking ids to names |
| `player_stats.py` | 2 | season statistics of every player (play-by-play + Kaggle) |
| `player_skill.py` | 2 | shooting skill by zone, shrunk, without the evaluated game |
| `player_roles.py` | 2 | hyper-roles: k-means on player statistics (k = 4, descriptive) |
| `touch_time.py`, `check_touch.py` | 2 | seconds with the ball in every state, and a check of that feature |
| `player_features.py` | 3 | adds the player features to shots and states (used by the shot-model scripts) |
| `oreb_value.py` | 3 | value of an offensive rebound, V_oreb |
| `shot_model.py` | 3 | shot model with five outcomes: training, evaluation by game, final hyperparameters |
| `tune_shot_model.py` | 3 | hyperparameter grids (forest and logistic regression) |
| `player_ablation.py` | 3 | the M0–M4 table: what each block of player information adds |
| `score_states.py` | 3 | value of the shot R(s) in every state, cross-fitted by game |
| `bellman.py` | 0, 4 | backward induction and its eight tests |
| `pf_value.py` | 4 | value of a personal foul, V_pf |
| `build_mdp.py` | 4 | k-means situations × seconds left = cells; the empirical chain |
| `shot_propensity.py` | 4, 5 | propensity model ("would a player shoot here?") and its comparisons |
| `solve_mdp.py` | 4 | Bellman solution, optimal thresholds, comparison of four policies |
| `report_figures.py` | 4 | figures of the optimal policy and of the policy comparison |
| `real_outcomes.py` | 5 | the decisions judged on the points actually scored (E6) |
| `shot_models_decisions.py` | 5 | the decisions of each shot model judged by the others (E6) |
| `cells_sensitivity.py` | 5 | sensitivity of the results to how the cells are built (E7) |
| `players_waiting.py`, `skill_threshold.py` | 5 | players on the court in the value of waiting and in the threshold (E7, App. D–E) |
| `foul_check.py` | 5 | are shooting fouls measured at the whistle an artefact? (E2) |
| `early_clock.py` | 5 | early in the clock: waiting against the advice |
| `borderline.py` | 5 | borderline decisions and the shot with the defender on the shooter (E8) |
| `compare_R.py` | optional | M0 against M2 in the decision model |
| `tool_model.py` | 6 | the tool's model: retraining on all games, `decide()`, examples, checks |
| `tool_sim.py` | 6 | Monte Carlo simulation of a possession for the tool |
| `tool_online.py` | 6 | recent-season shooting percentages from stats.nba.com (optional) |
| `cluster_gallery.py` | 6 | one typical moment per cluster, drawn for the report |
| `tool_app.py`, `tool_app.html`, `tool_icon.ico` | app | the interactive tool: server, page, icon |

### `tests/`

| File | Content |
|---|---|
| `make_synthetic_game.py` | builds games in the exact raw format, with a known ground truth |
| `test_pipeline.py` | seven checks of the data pipeline on those games (base pipeline, defects of the real logs, and-ones, game quality check, foul values, three-point zone at the release, offensive rebounds) |

### `results/`: every number of the reports

The folder names follow the order in which the work was done (`phase2` = shot
model, `phase3` = decision model, `players`, `blockB` = experiments, `blockC` =
borderline decisions, `tool`). The `.txt` files are the printed summaries of
the commands above; the `.csv` files are the tables behind the numbers and
figures.

| Folder | Content |
|---|---|
| `phase2/` | shot model M0: offensive-rebound value (`oreb_value.json`, `oreb_chains.csv`), tuning grids (`tuning_*.csv`), metrics (`metrics*.csv`), reliability plots (`reliability*.png`); the `_pl-skill-touch` files are the final model M2, `_noreb` and `_context` the variants; `check_oreb.txt`, `inspect.txt` |
| `players/` | player statistics and checks, hyper-roles (`roles_*.csv`, `roles_models.joblib`), the M0–M4 table (`ablation.csv`, `importance.csv`), tuning and summary of the final model (`tuning_M2.txt`, `fase2_M2.txt`, `states_M2.txt`) |
| `phase3/` | personal-foul value (`pf_value.json`, `pf_chains.csv`); k-means (`kmeans_k12.joblib`, `clusters_k12.csv/.png`, `build_scan.*`); thresholds C by second and cluster (`thresholds_k12_p0.05.csv`: with the 5% propensity constraint, the main result; `thresholds_k12.csv`: without), mean threshold by second (`e3_by_tau_*`), policy comparison (`e4_policies_*`), sweep over the constraint (`e4_prop_sweep_k12.csv`), transitions (`P_*.npy`); summaries `solve_k12_p5.txt`, `solve_k12_sweep.txt`, `propensity.txt`, `bellman_test.txt` |
| `blockB/` | experiments E2–E7 and the early-clock analysis: one `.txt` per command of step 5, with its tables (`real_*.csv`, `models_*.csv`, `cells_sensitivity_*.csv`, `players_waiting*`, `skill_threshold*`, `foul_check_*`, `early_clock_*`, `propensity_*.txt`) |
| `blockC/` | experiment E8: `borderline*.csv`, `borderline.txt`, `fig_borderline.png` |
| `tool/` | the tool: `examples.json` (examples shown in the app), `build.txt`, `demo.txt`, `sim_build.txt`, `online_2025-26.txt` |

The "E" numbers (E1–E8) are those of the experiments in the reports. In a few
file names inside `phase3/` (`e3_…`, `e4_…`) the numbers are internal and
older: `e3_` = optimal policy (now E4), `e4_` = policy comparison (now E5).

### `report/`

| File | Content |
|---|---|
| `report.tex`, `report.pdf` | the short report |
| `technical_report.tex`, `technical_report.pdf` | the technical report: every choice, check and experiment |
| `Shoot or Wait.pptx` | the slides of the presentation |
| `fig_court.png`, `fig_threshold.png`, `fig_sweep.png` | optimal policy (from `report_figures.py`) |
| `reliability.png` | calibration of the final shot model (copy of `results/phase2/reliability_pl-skill-touch.png`) |
| `fig_real_calibration.png`, `fig_models_policies.png` | E6 (data of `real_outcomes.py` and `shot_models_decisions.py`) |
| `fig_borderline.png` | E8 (from `borderline.py`) |
| `fig_clusters_front.png`, `fig_clusters_back.png` | typical moment of each cluster (from `cluster_gallery.py`) |
| `fig_tool.png` | screenshot of the interactive tool |

### `data/` (not versioned, except `games_used.csv`)

```
data/raw/tracking/          the 100 games used (.json, about 10 GB)
data/raw/archives/          the downloaded .7z archives (can be deleted after unpacking)
data/raw/rejected/          games set aside, with games_rejected.csv
data/raw/pbp/               2015-16_pbp.csv
data/raw/external/          all_seasons.csv (Kaggle, by hand)
data/raw/games_used.csv     the sample: archive, game id, coverage, shot clock   <- in the repository
data/raw/manifest.csv       every game checked (cache of the checks)
data/processed/             states.csv, chances.csv, qc.json, states_scored*.csv,
                            touch_time.csv, player_*.csv, players_tracking.csv
```

To unpack the tracking again from the archives, delete `data/raw/manifest.csv`
and run `download_data.py` again.

## What is not in the repository

The repository is small (about 12 MB). Everything below is left out because
it is large, comes from third parties, or can be rebuilt. The table says how to
get it back.

| What | Size | How to get it back |
|---|---|---|
| `.venv/` | about 80 MB | `pip install -r requirements.txt` (Installation) |
| `data/raw/` except `games_used.csv` | about 11 GB | `download_data.py` + Kaggle file by hand (steps 1–2) |
| `data/processed/` | about 310 MB | steps 1–3 (`states_scored_M0.csv`: M0 commands of step 3) |
| `results/phase2/oof_predictions*.csv` | 4 × 4.5 MB | `shot_model.py` (step 3) |
| `results/players/ablation_logloss_per_shot.csv` | 3.7 MB | `player_ablation.py` (step 3) |
| `results/phase3/mdp_states_k12.csv` | 19 MB | `build_mdp.py --k 12` (step 4) |
| `results/phase3/propensity.csv` | 5.7 MB | `shot_propensity.py` (step 4) |
| `results/tool/tool_model.joblib` | 30 MB | `tool_model.py build` (step 6) |
| `results/tool/sim_cells.joblib` | 4.7 MB | `tool_sim.py build` (step 6) |
| `results/tool/players_*.csv` | 70 KB | `tool_online.py --season 2025-26` (step 6, Internet) |
| LaTeX auxiliary files | – | written by `pdflatex` |

## Notes

- **Randomness.** Every random step has a fixed seed: the sample of games
  (`--seed 0`), the cross-validation folds (by game, five groups of 20 games),
  the forests, k-means and the bootstrap.
- **Evaluation by game.** All predictions used in the reports are out of
  sample by game: a state is never scored by a model that has seen its game.
- **Limitations.** They are discussed in the reports (Discussion). In short:
  - the tracking is a public mirror, not an official release;
  - shots are observed only where players chose to shoot, so R away from the
    observed shots rests on extrapolation;
  - the chain describes how NBA teams continued their possessions, not every
    way they could have continued;
  - the gain over the players' decisions is an upper bound.
- **Use of AI tools.** We used Claude (Anthropic) as an assistant for writing
  and testing code. The research questions, the modelling choices and the
  decision rules of the experiments were discussed and decided by us; we ran
  every script and every experiment on our own machine, and every number in the
  report comes from those runs.
