Experiment scripts are compatible with Linux and macOS.

## (macOS only) macOS compatibility setup

macOS to install some GNU-compatible binaries before all experiments scripts will work.

```
brew install coreutils gnu-getopt parallel
```

## Run storage and local plots

Use `bash experiments/run_bc_iid_experiments.sh` from an activated Python
runtime inside tmux. It validates the implementation, runs a short smoke test,
then completes classical training and plots. Atari runs only with `RUN_ATARI=1`. Defaults:
ten seeds, 50 evaluation episodes per point, 1,000 classical rounds, 200 Atari rounds, one retained sample per
round, and a minimum of one trajectory per round. The default algorithms are
`ftl ftrl bc bc_prefix`; `bc_iid` and `bc_pool` require an explicit `ALGOS`
override. All round-loop baselines default to cold refits of weights and
optimizer state. Stagger/FTRL use beta zero from the first rollout; BC-iid uses
beta one for expert-only collection.

Figures use **Stagger** and **BC-prefix**. Saved results retain the compatible
method keys `ftl` and `bc_prefix`. Routine reports omit seed-count/evaluation-count
sensitivity comparisons and paired-return-difference diagnostic figures unless
explicitly requested. Archived figures preserve their original bytes and labels.

Classical and Atari round-loop runs retain a checkpoint at round 0 and after
**every training round**, independently of evaluation. Linear policies save only
the trainable head in each `round-*.pt`, plus one shared `frozen-*.pt` sibling
containing the frozen weights and constructor metadata. Keep the shared file
with the round files when moving a run. `policy_utils.load_policy_checkpoint`
loads compact and older full checkpoints; restricted and capacity policies also
retain their dedicated loaders and capacity bindings. End-to-end policies save
full weights. These snapshots do not include optimizer or full resumption state.
Fixed offline BC still fits, saves and evaluates once at its budget.

Learning-curve defaults are 50 deterministic episodes at round 0, each round
through round 60, then rounds 80, 100, and so on, including the final round.
Configure these with `--eval-episodes`, `--eval-initial-rounds`, and
`--eval-interval`. Interval points remain multiples of the interval when the
early cutoff changes. `--eval-initial-rounds 0` disables the dense phase.
`--full-checkpoints` disables compact storage, and `--eval-only-checkpoints`
restores saving only evaluated rounds. Per-round retention fits data-independent
growing baselines every round, even when `skip_unreported_fits` was requested.

Atari evaluation uses a separate environment and counts Monitor episodes,
ending on game termination or the existing 10,000-base-frame limit (about
2,500 agent steps). Scores are unclipped returns under this capped protocol. Episodic-life `done` signals remain training trajectory boundaries,
but are not evaluation game boundaries. Normalization uses the same capped
episodes; legacy life-episode baseline caches are preserved before recomputation.
Image baseline self-CE is accumulated in bounded batches instead of retaining
all frames from 500 games.

For a frozen-CNN width study, prepare one-hidden-layer width-64 teachers with
`python -m imitation.experiments.ftrl.experts --prepare-atari-width-teachers`
(supply `--expert-cache-dir`, `--output-cache-dir`, `--workers`, and `--n-gpus`).
The conversion computes `ReLU(z) - ReLU(-z)` from the original logits, so it
needs no CNN training. Release requires logit/action parity on at least 50
Atari episodes (game end or 10,000-frame cap) and verified checkpoint identity. This preserves the
pretrained reference, rather than certifying global optimality.

Pass `--student-widths 32 16 8 4` to the existing Atari runner, pointing
`--expert-cache-dir` at these qualified teachers. Students have fresh hidden
and output layers over the complete frozen CNN. `--include-linear-control`
and `--linear-expert-cache-dir` schedule the original direct-logit control in
the same worker pool. Use `--eval-workers` to bound simultaneous frame-retaining
evaluations independently of fitting/collection concurrency. All widths have
distinct results, checkpoints and coverage paths. The width overview includes
every declared width and the width-64 teacher. This is a capacity stress study;
a narrower architecture alone does not establish an agnostic hypothesis class.
Because the recovered teacher is linear over bounded CNN features, widths
`w >= actions - 1` can reproduce its probabilities exactly: 20 of the 28
game/width pairs meet this sufficient bound. The other eight are unresolved,
not proven outside the student class. Per-evaluation truncation rates are
recorded and plotted; the cap must be considered when interpreting returns.
Expert qualification and normalization keep their separate evaluation budgets.

Every invocation gets one UTC timestamp as its run ID. Set `EXP_RUN_ID` to a
recognizable name or an existing ID to resume that run. All child launchers
inherit it. `EXP_RUNS_DIR` can relocate the entire run collection.

```text
experiments/runs/<run-id>/
  manifest.json
  status.txt
  data/
    classical/     # metrics, checkpoints, datasets, scratch, TensorBoard
    atari/
    smoke/
  plots/
    classical/{learning_curves,coverage,runtime}/
    atari/{learning_curves,coverage,runtime}/
  logs/
```

The local plot mirror is `experiments/plots/<run-id>/classical/` and `atari/`.
The private sync script's `pull [run-id]` command transfers image and PDF plots
only. It excludes raw metrics, NPZ caches, trajectories, checkpoints, and logs.
Its `push` command transfers Git-tracked code instead of recursively sending
local result trees. Historical plots use run folders named `legacy-*`.
Raw archives stay on the execution machine.

The classical `--zoom-classical-return` option chooses each task's linear
return limits from the second half of its displayed mean curves and
uncertainty bands, adds 10% padding, and uses a minimum span of 0.10.
The full annotation-budget axis remains visible. Early points outside the
range are disclosed. The report renderer applies the same rule independently
to each environment and observation or capacity condition.

Every plots-only pull builds `imitation_learning_experiment_results.pdf`
on the execution machine and places it at the root of the run's local plot
directory. The bookmarked review includes current learning curves, runtime,
diagnostics, and the lowest available coverage seed per task and arm. All
coverage seeds remain available as separate images. Older PDF bytes are
archived when the published plots change. The compiler requires Pillow and
ReportLab in the execution Python environment (`pip install -e ".[reports]"`).

To build the PDF immediately after rendering, use
`python experiments/compile_results_pdf.py --plots-dir <run>/plots --run-id <id>`.
The publication command also supports `--refresh --results-pdf`.
Standalone coverage launchers use the classical plot layout by default. For
an Atari coverage run, set `EXP_PLOTS_COVERAGE` to the run's Atari plot root.

The review layout has one current `learning_curves/` directory and one
`coverage/<environment>/` directory per task. Preserve the per-seed arrival
heatmap and separate overlap map. Put excluded probes in `diagnostics/` and
superseded renders or older pilots in the run's `archive/`. Names such as
`concise-*` and `reviewed-*` are internal rendering revisions, not current
review folders. New scientific protocols use a separate run ID.

`experiments/publish_plot_view.py` exports a stable view after rendering. An
optional private `experiments/.local/plot-layouts/<run-id>.json` explicitly
routes approved revision directories to current paths and other revisions to
`archive/`. With no policy, native output paths are preserved and flat coverage
images are grouped by environment. `--refresh` stages a complete replacement,
keeps previous active figure bytes in the archive, refuses changed bytes at
immutable archive paths, and excludes numerical artifacts. Concurrent refreshes
of the same view are refused. The sync wrapper exports this view on the execution
machine, downloads only images/PDFs to temporary staging, then refreshes the
main checkout's public plot mirror. Repeated pulls preserve local-only archives
and Markdown review indexes without recreating renderer revision folders.
Install the helper and any private policy through the existing wrapper's
`push-selected` before pulling from a newly configured execution tree.

Budget overrides: `CLASSICAL_ROUNDS`, `ATARI_ROUNDS`, `SEEDS`,
`SAMPLES_PER_ROUND`, and `TRAJECTORIES_PER_ROUND`. Worker overrides:
`CLASSICAL_WORKERS` and `ATARI_WORKERS`. `ENVS` filters classical
environments and `ATARI_ENVS` separately filters the optional Atari stage. Coverage follows the training seed
count by default; set `COVERAGE_SEEDS` to change that list.
`SOURCE_REVISION` records the exact source commit when the execution checkout
is populated by file sync. Detailed per-result metadata also includes a source
hash and all experiment settings.

## Scripts

### Stagger, FTRL, BC-iid, and fixed BC

The learning-curve and coverage sweeps run `ftl`, `ftrl`, `bc_prefix`, and `bc` by default.
BC-iid replaces the former `bc_dagger` growing-dataset baseline.

BC-iid collects fresh complete trajectories using the same expert policy as BC,
with deterministic expert actions throughout every round. It uniformly samples
`--samples-per-round` distinct trajectories and one state from each
(default 1), accumulates them, and trains with Stagger's zero-L2 objective, optimizer,
cold-start setting, and early-stopping rules. Evaluation uses the current learned
policy: once before training, then after the first, scheduled, and final rounds.

`--trajectories-per-round` (alias `--traj-per-round`) sets the minimum number of
complete trajectories per round, default 1. Extra trajectories are collected
when needed to supply the retained sample count. The learning-curve x-axis counts
retained training observations, not all environment steps or expert queries.
Stagger/FTRL default to learner-only rollouts (`--beta-rampdown 0`). A positive
`--beta-rampdown` explicitly restores linear expert mixing for an ablation.

Fixed BC defaults to `prefix`: it keeps the first transitions in temporal order
from its expert dataset. Stagger/FTRL and BC-iid default to `uniform`.
`--subsample-strategy uniform` explicitly selects uniform sampling for BC too;
`--subsample-strategy prefix` is available for runs that exclude BC-iid.
BC-iid always requires uniform sampling. Training minibatches may still shuffle;
`prefix` describes data selection, not optimizer minibatch order.

Example BC-iid run with one retained sample per round:

```bash
python -m imitation.experiments.ftrl.run_experiment \
    --envs CartPole-v1 --algos bc_iid --seeds 1 \
    --samples-per-round 1 --traj-per-round 1 --n-rounds 100 \
    --output-dir experiments/runs/bc_iid_v1/data/classical
```

Use a fresh output directory when comparing the new baselines. Existing
`bc_dagger` result files represent a different method and are not renamed or
reused as BC-iid results.

### Phase 1: Generate expert demonstrations from models.

Run `experiments/rollouts_from_policies.sh`. (Rollouts saved in `output/train_experts/`).
Demonstrations are used in Phase 2 for imitation learning.

### Phase 2: Train imitation learning.

Run `experiments/imit_benchmark.sh --run_name RUN_NAME`. To choose AIRL or GAIL, add the `--airl` and `--gail` flags (default is GAIL).

To analyze these results, run `python -m imitation.scripts.analyze with run_name=RUN_NAME`. Analysis can be run even while training is midway (will only show completed imitation learner's results). [Example output.](https://gist.github.com/shwang/4049cd4fb5cab72f2eeb7f3d15a7ab47)

### Phase 3: Transfer learning.

Run `experiments/transfer_learn_benchmark.sh`. To choose AIRL or GAIL, add the `--airl` and `--gail` flags (default is GAIL). Transfer rewards are loaded from `data/reward_models`.

### Coverage / recoverability / runtime (post-hoc analysis)

After a classical sweep (e.g. `run_learning_curves.sh`), visualize state coverage
and the DAgger recoverability constant, and summarize wall-clock:

```
./experiments/run_coverage_analysis.sh          # CartPole Phase 1
```

- **t-SNE coverage** (`plot_tsne_coverage`): one shared embedding per env, one panel
  per algorithm, colored by data-arrival round. Override the projection with
  `--perplexity`/`--tsne-seed`; embeddings are cached next to the PNG.
- **Recoverability** (`plot_recoverability`): distribution of
  mu(s)=max_a Q-min_a Q from a separately-trained DQN reference expert (the figure
  states this provenance and shows DQN vs PPO return). Interactive IL benefits when
  mu(s) << J.
- **Runtime** (`aggregate_runtime`): `runtime.csv` + grouped bar chart from the
  per-run `elapsed_seconds` already stored in result JSONs.

#### Atari + all-classical (Phase 2)

Recoverability dispatches by env family: exact `env.P` for toy-text (FrozenLake,
CliffWalking, Taxi), pretrained `sb3/dqn-<Game>` for Atari, per-env tuned DQN for
continuous classical (CartPole/Acrobot/MountainCar/LunarLander). Blackjack skips μ.
t-SNE uses the expert CNN features for Atari, StandardScaler otherwise.

Generate viz for an existing sweep:
```
./experiments/gen_coverage_viz.sh experiments/runs/YOUR_RUN_ID/data/classical \
    CartPole-v1 Acrobot-v1 MountainCar-v0 LunarLander-v2 FrozenLake-v1 CliffWalking-v0 Taxi-v3 Blackjack-v1
./experiments/gen_coverage_viz.sh experiments/runs/YOUR_RUN_ID/data/atari \
    PongNoFrameskip-v4 BreakoutNoFrameskip-v4 QbertNoFrameskip-v4 SeaquestNoFrameskip-v4
```

## Hyperparameter tuning

Add a named config containing the hyperparameter search space and other settings to `src/imitation/scripts/config/parallel.py`. (`def example_cartpole_rl():` is an example).

Run your hyperparameter tuning experiment using `python -m imitation.scripts.parallel with YOUR_NAMED_CONFIG inner_run_name=RUN_NAME`.

Analyze imitation learning experiments using `python -m imitation.scripts.analyze with run_name=RUN_NAME source_dir=~/ray_results`.

View Stable Baselines training stats on TensorBoard (available for regular RL, imitation learning, and transfer learning) using `tensorboard --log_dir ~/ray_results`. To view only a subset of TensorBoard training progress use `imitation.scripts.analyze gather_tb_directories with source_dir=~/ray_results run_name=RUN_NAME`.

## Learner evaluation and fitting

The classical and Atari campaign launchers evaluate the learner at round 0,
every 50 rounds, and the final round, using one deterministic-policy episode
per point. Fixed offline BC is fitted and evaluated once. Use
`--eval-episodes` to change the learner evaluation sample count, or
`--final-eval-episodes` to increase only the final count. A single episode is
noisy in stochastic environments such as Blackjack. These settings do not
change expert qualification or normalization baselines.

The default `--fit-rule train-loss-plateau/1` uses all retained training
labels with no validation split. A fit ends when training loss plateaus,
reaches its loss target, or hits a cap. The campaign disables stopping the
whole run on an evaluation plateau. Under the legacy `--fit-rule epoch-cap/1`,
`--no-inner-early-stop` selects fixed epochs on the full dataset. Use a fresh
run ID when comparing protocols so older outputs remain intact.

## Required publication for new studies

Follow the experiment storage and result publication rules in `../AGENTS.md`. Raw experiment artifacts and numerical analysis stay on the execution server. Only figures are mirrored into the main checkout at `experiments/plots/<run-id>/{classical,atari}/{learning_curves,coverage,runtime}`. This applies equally to worktree launches, new baselines, pilots, and diagnostics. A run is not delivered until its expected labeled figures appear there. Preserve per-seed t-SNE arrival heatmaps and separate overlap maps.

## Agnostic-setting proposal

See [the experiment plan](AGNOSTIC_EXPERIMENT_PLAN.md) for the one-week,
pilot-calibrated study, misspecification controls, and equal-budget comparisons.
The restricted learner modes and controlled MDP are proposed work, not yet
implemented by this baseline-default change.

## Required publication for new studies

Follow the experiment storage and result publication rules in `../AGENTS.md`. Raw experiment artifacts and numerical analysis stay on the execution server. Only figures are mirrored into the main checkout at `experiments/plots/<run-id>/{classical,atari}/{learning_curves,coverage,runtime}`. This applies equally to worktree launches, new baselines, pilots, and diagnostics. A run is not delivered until its expected labeled figures appear there. Preserve per-seed t-SNE arrival heatmaps and separate overlap maps.
