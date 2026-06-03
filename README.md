<h3  align="center">⚔️ Adversarial Attacks against Closed-Source MLLMs via Feature Optimal Alignment</h3>
<p align="center">
  <img src="https://visitor-badge.laobi.icu/badge?page_id=jiaxiaojunQAQ.FOA-Attack" alt="访客统计" />
  <img src="https://img.shields.io/github/stars/jiaxiaojunQAQ/FOA-Attack?style=social" alt="GitHub stars" />
  <img alt="Static Badge" src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" />
</p>

<p align="center">

> **FOA-Attack** is proposed to enhance adversarial transferability in multimodal large language models by optimizing both global and local feature alignments using cosine similarity and optimal transport.

## 💥 News
- **[2025-09-19]** Our paper has been **accepted to NeurIPS 2025**! 🎉
- **[2025-05-29]** We release the FOA-Attack code! 🚀

## 💻 Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## 🛰️ Quick Start

```bash
python generate_adversarial_samples_foa_attack.py
python blackbox_text_generation.py -m blackbox.model_name=gpt4o,claude,gemini
python gpt_evaluate.py -m blackbox.model_name=gpt4o,claude,gemini
python keyword_matching_gpt.py -m blackbox.model_name=gpt4o,claude,gemini
```

## Current FOAttack Main Path

- The integrated `FOAttack.py` main path focuses on adversarial image generation
  plus structured optimization logging (`attack_results.json` / `attack_summary.json`).
- Legacy cluster-based blackbox retry/evaluation (`cluster=3/5` retry loop) is not part
  of the new main path and should be treated as an external/legacy evaluation workflow.

## ⚙️ Start (automatic selection of cluster centers)

```bash
python FOAttack.py
```

## Experiment Management

This repository keeps one source codebase and tracks experiment variants in `experiments/` as lightweight metadata.

### Why only one src codebase

- Reproducibility is defined by `config + command + commit`, not copied source snapshots.
- Comparison across runs is easier when all runs reference the same code history.
- Maintenance cost is lower because fixes happen once.

### Create a new experiment

```bash
python scripts/new_exp.py \
  --name fas2h_clip3_topk32_seed42 \
  --config config/ensemble_3models_100.yaml \
  --data-version unknown \
  --seed 42
```

### Archive / deprecate experiments

```bash
python scripts/archive_exp.py \
  --exp experiments/active/20260528_fas2h_clip3_topk32_seed42 \
  --to archive \
  --reason "stable and reproducible baseline"
```

Use `--to graveyard` for deprecated or failed directions.

### Find experiments

```bash
python scripts/find_exp.py --keyword fas2h
python scripts/find_exp.py --date 20260528
python scripts/find_exp.py --status active
python scripts/find_exp.py --metric asr
```

### Summarize one experiment

```bash
python scripts/summarize_exp.py --exp experiments/active/20260528_fas2h_clip3_topk32_seed42
```

### What every experiment must record

- `config.yaml`
- `command.sh`
- `git_commit.txt`
- `data_version.txt`
- `README.md`
- `failures.md`
- `summary.json`
- `logs/`

### Recommended naming

- `YYYYMMDD_<method>_<model>_<key_hparams>_seed<seed>`
- Example: `20260528_fas2h_clip3_topk32_seed42`

### How to record failed experiments

- Keep failure signatures and debugging actions in `failures.md`.
- Move non-promising runs into `experiments/graveyard/` with explicit reason.

### Why seed/dependency/data/commit metadata matter

- Seed: controls randomness and allows exact reruns.
- Dependency/runtime versions: explain numerical differences across environments.
- Data version: disambiguates dataset revisions.
- Git commit id: pins the exact code state.

### Minimal local verification

```bash
python -m unittest tests/test_experiment_scripts.py -v
```

## 💖 Acknowledgements
This project is built on [M-Attack](https://github.com/VILA-Lab/M-Attack). We sincerely thank them for their outstanding work.
