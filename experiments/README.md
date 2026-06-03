# Experiment Directory Management

This repository uses `experiments/` to keep lightweight, reproducible, and auditable experiment records.

## Directory Roles

- `experiments/active/`: ongoing experiments, recently run or currently under analysis.
- `experiments/archive/`: completed experiments with useful conclusions.
- `experiments/graveyard/`: failed or deprecated experiments that are still worth keeping for traceability.

## Required Files Per Experiment

Each experiment directory should include:

- `config.yaml`: copied config used for this run.
- `command.sh`: runnable command or command template.
- `git_commit.txt`: git commit id at creation time.
- `data_version.txt`: data version + creation metadata.
- `README.md`: goal, changes, observations, and conclusion.
- `failures.md`: failure log and debugging notes.
- `summary.json`: machine-readable summary with metrics and status.
- `logs/`: runtime logs.

Recommended optional files:

- `metrics.csv`: step/epoch metrics for plotting.
- `captions.jsonl`, `judge_scores.jsonl`: evaluation artifacts.
- `archive_note.md`: archive/deprecation reason trail.

## Naming Convention

Use:

- `YYYYMMDD_<short_name>`

Examples:

- `20260526_fas2h_clip3_topk32_seed42`
- `20260528_foa_replace_local_seed123`

Keep `<short_name>` concise and include key settings (`model`, `mode`, `seed`, `major hyperparams`).

## Failure Recording

When an experiment fails:

- keep it in `active/` while debugging;
- write concise failure records in `failures.md`;
- when no longer pursued, move to `graveyard/` with explicit reason.

Failure records should include:

- timestamp
- command
- error signature
- suspected cause
- next action

## 3-Month Reproducibility Checklist

Before archiving, verify each experiment has:

- config snapshot (`config.yaml`)
- exact command (`command.sh`)
- git commit id (`git_commit.txt`)
- data version (`data_version.txt`)
- seed value (in config and/or summary)
- final metrics summary (`summary.json`)
- failure trail (`failures.md`) for non-successful runs

## Lifecycle

1. Create a new experiment under `active/`.
2. Run and update logs/summary.
3. Move to:
   - `archive/` if useful,
   - `graveyard/` if deprecated/failed.
