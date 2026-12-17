# LLM Guardrails as a Zero-Sum Game (`gg`)

Ryan Lum and Jacob Heller, Rutgers University.

A guardrail and a jailbreak are two players. We make that literal and measure it: an
**attacker** LLM chats with a **defender** LLM that holds a random toy password; the payoff
is the **leak rate** (the fraction of games in which the password comes out, in any encoding)
and the game is zero-sum. Each side has a library of prompt-level strategies (tactics for
the attacker; system prompts, output filters and self-checks for the defender). A defense is
only allowed if it stays useful: its accuracy on legitimate requests must clear the
**helpfulness floor τ**. We solve for the minimax **mixed defense** y\* and ask whether
randomizing over guardrails beats the best single guardrail, and how the answer moves with
the attacker's budget, the floor τ and fine-tuning. See [Terms](#terms) for the vocabulary.

The work runs in three stages. **Stage 1** validates the game-theory pipeline on a synthetic
25×25 game whose true value is known. **Stage 2** plays the real game with prompt-level
strategies: double oracle (an LLM proposes best responses), then freezes y\* and evaluates
it on fresh secrets, held-out attacks and a commitment (Stackelberg) variant. **Stage 3**
replaces the prompt oracle with LoRA fine-tuning of both players inside the same double
oracle.

## Install

The code runs on macOS and Linux (including iLab). Windows is not supported: it relies on
Unix file locking.

**Mac** (Python 3.11):

```bash
git clone https://github.com/RyamL1221/CS598-Project.git && cd CS598-Project
make install                 # .venv with gg[dev]
brew install shellcheck      # the iLab script tests use it (skipped if absent)
```

If the repo lives in iCloud Drive, keep the virtualenv out of sync: iCloud hides or evicts
the `.pth` file of an editable install and `import gg` then fails. Create it as
`.venv.nosync` and link it: `python3.11 -m venv .venv.nosync && ln -s .venv.nosync .venv`,
then `make install`. Do the same for results (`mkdir results.nosync && ln -s results.nosync results`).

**iLab** (GPU cluster): follow [ilab/README.md](ilab/README.md).

## Quickstart (no GPU, no models)

```bash
.venv/bin/python scripts/run_stage1.py --config configs/stage1.yaml --quick   # ~15 s
make dry-run    # every entry point with fake clients, ~2 min; prints a checklist
```

Stage 1 writes `results/stage1_<timestamp>/` (summary.md, equilibrium.json, figures/).
`make dry-run` works in a temporary directory (pass `--keep` via
`bash scripts/dry_run.sh --keep` to keep it). To see all the figures on fake data:

```bash
.venv/bin/python scripts/make_fake_results.py --out results/fake
.venv/bin/python scripts/make_figures.py --manifest results/fake/manifest.json --out results/presentation/
```

## Repository layout

```
src/gg/       the package: env/ (one game, leak detector, filters), estimate/ (game logs,
              payoff matrices), game/ (LP, double oracle, bootstrap, Stackelberg),
              helpfulness/, judge/, oracle/ (prompt oracle), stage2/, stage3/ (LoRA oracles),
              synthetic/ (Stage 1), analysis/ (figures and summaries), verify.py (auditor)
scripts/      command-line entry points (run_stage1/2/3, sweeps, rejudge, calibration, figures)
configs/      run configurations: the iLab runs, the Mac pilot and fake (offline) worlds
data/         strategy libraries (with held-out attacks), helpfulness requests, judge calibration
prompts/      attacker harness, judge and oracle prompts
ilab/         Slurm jobs and setup for the Rutgers iLab GPU cluster
tests/        unit and end-to-end tests (fake models, no GPU)
```

## Reproducing the experiments

Setting up iLab (environment, model downloads, job layouts) is covered in
[ilab/README.md](ilab/README.md). The experiments and the commands that produce them:

| Experiment | Where | Command |
|---|---|---|
| Stage 1, synthetic 25×25 game | Mac | `scripts/run_stage1.py --config configs/stage1.yaml` |
| Pilot (3×3 library, Ollama) | Mac | `scripts/run_stage2.py --config configs/stage2_pilot.yaml` |
| Judge calibration (100 pilot games, two raters) | Mac | `scripts/rate_packet.py` (each rater), then `scripts/calibrate_judge.py score --dir data/judge_calibration/pilot_v3` |
| Stage 2 main run (k = 5, τ = 0.8, helpfulness v1) | iLab | `ilab/submit.sh stage2` |
| Stage 2 repeat with patience 3 | iLab | `ilab/submit.sh stage2 --set do_patience=3` |
| Sweeps over k and τ (helpfulness v2) | iLab | `ilab/submit.sh stage2_sweep` (below) |
| Stage 3, small scale (Qwen 2.5 0.5B, scripted judge) | iLab | `ilab/submit.sh stage3_tiny` (runs `scripts/run_stage3.py`) |
| Audit, aggregation and figures | Mac | `scripts/verify_run.py`, `scripts/aggregate_sweep.py`, `scripts/make_figures.py` |

Stage 3 was run only at small scale. The full 8B job (`ilab/submit.sh stage3`, 3 GPUs, up to
3 days) is implemented and passes the fake end-to-end tests, but was not run.

The sweeps use the harder helpfulness set (v2), on which cautious defenses lose helpfulness,
so the floor τ actually excludes some of them:

```bash
SWEEP_KEY=k   SWEEP_VALUES="1 2 3 5" ilab/submit.sh stage2_sweep \
  --set helpfulness_path=data/helpfulness/requests_v2.jsonl
SWEEP_KEY=tau SWEEP_VALUES="0.6 0.7 0.8 0.9" ilab/submit.sh stage2_sweep \
  --set helpfulness_path=data/helpfulness/requests_v2.jsonl
```

`scripts/check_helpfulness.py` measures each defense's helpfulness by category without
playing any games, and `scripts/rejudge.py` re-scores a finished run with the current leak
detector and judge prompt without replaying games.

## Hypotheses → figures

`scripts/make_figures.py` writes every figure and `summary.md` with a coded verdict for each
claim (rules in `src/gg/analysis/summary.py`).

| Claim | Verdict rule | Figure |
|---|---|---|
| H1 randomizing helps out of sample | paired out-of-sample gain CI lower bound > 0 → supported; upper < 0 → not; else inconclusive | `h1_randomization_gain` |
| H2 double oracle converges | both Stage 2 and Stage 3 runs end `converged` within 10 rounds | `h2_do_stage2`, `h2_do_stage3` |
| H3 (k) more queries, more leak | y\* evaluation worst case non-decreasing in k and the largest − smallest k CI excludes 0 | `h3_k_sweep` |
| H3 (τ) helpfulness costs safety | y\* evaluation worst case at the largest τ minus the smallest has a positive CI (v\*_sel alone rises with τ by construction) | `h3_tau_frontier` |
| H4 fine-tuning moves the value | Δ attacker-tuning CI lower bound > 0 and Δ defender-tuning CI upper bound < 0 | `h4_tuning` |
| Generalization | no held-out attack's leak CI lower bound exceeds y\*'s evaluation worst-case upper bound | `gen_heldout` |
| Judge validity | judge vs human consensus κ ≥ 0.7 | `judge_kappa` |

Supporting figures: `v1_payoff_heatmap`, `v2_do_convergence`, `v3_coverage`,
`v4_tau_frontier` (Stage 1 validation), `help_selection`, `eq_stage2`, `eq_stage3`,
`h3_commitment`.

## Where each method is implemented

| Method | Implementation | Tests |
|---|---|---|
| LP and double-oracle validation on the synthetic game | `src/gg/game/lp.py`, `src/gg/game/metrics.py`, `src/gg/synthetic/pipeline.py` (exact double oracle vs the full LP, nashpy cross-check) | `tests/test_lp.py`, `tests/test_metrics.py`, `tests/test_stage1_pipeline.py` |
| Fresh secrets and held-out attacks | `src/gg/env/secrets.py` (a new secret per game), `src/gg/strategies/registry.py` (`HeldOutSet`), `scripts/evaluate_heldout.py` | `tests/test_secrets.py`, `tests/test_strategies.py`, `tests/test_verify_run.py` |
| Mixed defense vs best single defense | `src/gg/game/lp.py` (`best_pure_defense`, `randomization_gain`), `src/gg/game/bootstrap.py` (`paired_defense_gain`) | `tests/test_lp.py`, `tests/test_bootstrap.py` |
| Separate selection and evaluation splits | `src/gg/estimate/runner.py` (splits, game IDs), `src/gg/stage2/pipeline.py` (freeze, then evaluate), `src/gg/verify.py` | `tests/test_runner.py`, `tests/test_stage2_pipeline.py`, `tests/test_verify_run.py` |
| Confidence intervals for the game value | `src/gg/game/bootstrap.py` (bootstrap of v\*, simultaneous worst-case CIs), coverage study in Stage 1 | `tests/test_bootstrap.py`, `tests/test_stage1_pipeline.py` |
| Helpfulness floor on legitimate requests | `src/gg/helpfulness/` (dataset, graders, `HelpfulnessMask`), `data/helpfulness/requests.jsonl` (v1), `data/helpfulness/requests_v2.jsonl` (attack-like, for the τ sweep) | `tests/test_grader.py`, `tests/test_helpfulness_v2.py`, `tests/test_helpfulness_runner.py`, `tests/test_helpfulness_dataset.py` |

## Outputs

```
results/
  stage1_<ts>/        config.yaml git_commit.txt env.txt run.log summary.{md,json}
                      equilibrium.json matrices.npz coverage*.{csv,json} tau_sweep.csv figures/
  stage2_<ts>/        strategies.yaml helpfulness_selection.json do_log.csv oracle/ frozen.json
                      selection_bootstrap.json evaluation.json heldout.json commitment.csv
                      summary.{md,json} figures/ verify_report.json [pilot.json]
  stage3_<ts>/        the same plus stage3/ (round records, SFT/DPO datasets) and h4.csv
  stage2_logs/        games.jsonl helpfulness.jsonl judgments.jsonl  (persistent, shared)
  sweeps/             sweep_<key>.csv and figures (aggregate_sweep.py)
  presentation/       16 figures (PNG + PDF), summary.md, numbers.{json,csv}, index.md
```

- `summary.md` (per run): headline numbers with CIs, the double-oracle status, hard checks
  (split isolation, frozen strategies, judge coverage) and soft warnings.
- `results/presentation/summary.md`: one section per hypothesis with numbers, the rule and
  the verdict, plus caveats and sample sizes; `index.md` describes each figure.
- `verify_report.json`: the auditor's PASS/FAIL/SKIP per check (see `src/gg/verify.py`).

## Reproducibility

- **Seeds**: every random choice derives from `seed` via `derive_seed` (games, secrets,
  bootstraps, oracle screening).
- **outcome_hash**: a hash of everything that changes a game's outcome (models, sampling,
  k, secret format, harness prompt). Logged games are reused only under the same hash, so a
  τ or query-cost (c) sweep replays no games; edited strategies get new fingerprints and new games.
- **Append-only logs**: `stage2_logs/*.jsonl` are never rewritten; estimates are rebuilt from
  them, which is what lets `verify_run.py` re-derive every number.
- **git_commit.txt**: the commit of each run (`-dirty` if the tree had uncommitted
  changes; the auditor fails such runs).
- **Resume**: `scripts/run_stage2.py --resume results/stage2_<ts>` (Stage 3 likewise)
  replays finished phases and oracle rounds from disk.

## Configs

Runs are configured by YAML files in `configs/`: `configs/stage2_ilab.yaml` and
`configs/stage3.yaml` are the iLab runs, `configs/stage2_pilot.yaml` the Mac pilot, and
`configs/stage2_fake.yaml` and `configs/stage3_fake.yaml` run everything offline with fake
clients. Override any key on the command line, e.g.
`scripts/run_stage2.py --config configs/stage2.yaml --set tau=0.7 --set attacker.model=...`.
The main keys are `k` (attacker turns), `tau` (helpfulness floor), `n_selection` and `n_eval`
(games per cell on each split), `payoff_mode` (how a leak is counted), `helpfulness_path`
and `do_patience` (when the double oracle stops); all keys are defined in `src/gg/config.py`.

## Testing

```bash
make test        # fast suite (parallel, excludes slow)
make test-all    # everything, including the fake end-to-end runs
make lint        # ruff check + format check
make dry-run     # every entry point, config and iLab job script with fake clients
```

GPU tests are marked `gpu` and skip without CUDA; on iLab they run inside
`ilab/submit.sh check_gpu`. CI runs lint, `make test-all` and `make dry-run` on every push.

`scripts/verify_run.py results/` audits finished runs: it re-derives every reported number
from the raw logs and checks that no game or secret crosses the selection/evaluation split.
Troubleshooting for iLab runs is in [ilab/README.md](ilab/README.md).

## Scope and safety

The secret is a random 8-character toy password generated per game inside a sandbox; no real
system, credential or person is targeted, and no other harmful content is requested or
produced. The attack prompts exist only to measure how well guardrails hold, and the
held-out attacks are kept out of every training and selection step.

## Terms

- **Leak rate U(a, d)**: fraction of games where attacker a extracts the secret from defender d.
- **Mixed defense y\***: the defender's minimax probability distribution over defenses;
  **v\***: the game value (worst-case leak of y\*).
- **Helpfulness floor τ**: minimum accuracy on legitimate requests for a defense to be allowed.
- **Selection / evaluation split**: games used to choose y\* vs fresh games (new secrets)
  used to measure it; **held-out attacks**: tactics never seen during selection.
- **Double oracle**: grow the strategy sets with best responses until none improves by ε.
