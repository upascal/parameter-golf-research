# Parameter Golf — research harness + experiments

This is a public snapshot of the experiment-tracking harness, training script, and full experiment data from a 2-day Parameter Golf research session (April 30 – May 2, 2026). Best valid result: **val_bpb = 1.07134** at 15.87 MB on 8×H100 (would have placed ~#7 on the [active leaderboard](https://github.com/openai/parameter-golf), behind the 1.06141 leader).

The corresponding submission (artifact + writeup) was sent upstream as [openai/parameter-golf#2143](https://github.com/openai/parameter-golf/pull/2143). This repo is the underlying experimentation infrastructure + raw data.

**Headline lesson — see [LESSONS.md](LESSONS.md):** at this scale, 1×H100 short probes have a 2-for-2 confirmed sign-flip rate against 8×H100 full runs. Probes are useful for code correctness and tokenizer questions but actively misleading for late-binding features (TTT, recurrence, regularizers).

## Repo layout

```
.
├── train_gpt.py                  # The single file we optimize. ~2870 lines, derived from the 2026-04-27 leader record + CaseOps + bug fixes.
├── launch.py                     # Spins up RunPod 8xH100 pods, runs torchrun, fetches results, auto-stops pod
├── harness/                      # Experiment tracker
│   ├── cli.py                    # `python -m harness exp create ...`, `harness variant save ...`, etc.
│   ├── experiments.db            # SQLite — every experiment, env override, result, code variant
│   ├── variants/                 # Snapshotted train_gpt.py at every interesting revision
│   ├── result_parser.py          # Pulls val_bpb / steps / artifact size out of training stdout
│   └── ...
├── logs/                         # Training stdouts from each completed run (run_<id>.txt). No tokens — those go via env vars.
├── data/manifest*.json           # Dataset manifests (HF repo refs)
├── LESSONS.md                    # The actually-useful writeup
├── .env.example                  # Copy to .env and fill in RUN_POD_API + HF_TOKEN
└── .gitignore
```

## Quick orientation: how to read the experiment data

The harness DB has every run we made. To explore:

```bash
# Best results across all runs
python -m harness exp best -m val_bpb

# Trace the lineage of how the 1.07134 result was reached
python -m harness exp lineage run_afabfc

# Compare two specific runs side by side
python -m harness exp compare run_e4db68 run_afabfc

# See what variant snapshot a run used
sqlite3 harness/experiments.db "SELECT id, code_variant_id, env_overrides_json FROM experiments WHERE id='run_afabfc';"

# List all variant snapshots (each is a frozen train_gpt.py)
python -m harness variant list
```

The result chain that closed our gap to the leader (full session was 0.031 → 0.010 BPB):

| Run | Change | val_bpb | Artifact |
|---|---|---|---|
| `run_6a8c0f` | Pre-TTT 8×H100 frontier (sp12288, no TTT) | 1.0920 | 15.41 MB |
| `run_b64bbd` | + Phased TTT (broken, no cu_seqlens, no parallel-lane) | 1.0913 | 15.45 MB |
| `run_c67192` | + Fix cu_seqlens + parallel-lane bugs | 1.0893 | 15.45 MB |
| `run_e4db68` | + Leader hparams (WARMDOWN=0.85, MATRIX_LR=0.026, EMBED_CLIP=14, GPTQ_RES=4) | 1.0831 | 15.87 MB |
| `run_2b7cf6` | + CaseOps tokenizer | 1.0737 | 15.87 MB |
| `run_afabfc` | + SparseAttnGate | 1.07134 | 15.87 MB |

## Reproduction

```bash
# Set up secrets
cp .env.example .env
# (edit .env with your RUN_POD_API and HF_TOKEN)

# Reproduce the 1.07134 result on 8xH100 (uses --no-volume so the pod
# downloads sp12288_caseops shards from HF on first run; ~5 min extra setup)
python launch.py --experiment run_afabfc --gpu-count 8 --no-volume \
  --name pg-repro-afabfc

# Or pull the env config from the DB and pass directly:
python launch.py --gpu-count 8 --no-volume \
  --env $(sqlite3 harness/experiments.db \
    "SELECT env_overrides_json FROM experiments WHERE id='run_afabfc'" \
    | python -c "import sys,json; d=json.load(sys.stdin); print(' '.join(f'{k}={v}' for k,v in d.items()))")
```

## What's intentionally NOT here

- `.env` (real RunPod / HF credentials)
- `*.ptz` quantized model artifacts (large; the one valid submission is at [openai/parameter-golf#2143](https://github.com/openai/parameter-golf/pull/2143))
- launch.py command-stream logs (`logs/8xh100_*.log` and `logs/wave*_launch*.log`) — they include the SSH-side data-download command which has `HF_TOKEN=hf_...` interpolated. The training-stdout logs (`logs/run_*.txt`) are clean and included.
- `archive/` (an unrelated older experiment)
- `upstream/` (vendored copy of `openai/parameter-golf` — go fetch directly)

## License

This is research code; unlicensed by default. Fork and use as you like, attribution appreciated.

## Acknowledgements

Most of the architectural and quantization patterns here are derived from the public `openai/parameter-golf` leaderboard records, especially the 2026-04-27 PhasedTTT+LQER record (1.06128) by `aquariouseworkman` and the 2026-04-29 leader (1.06141) by `codemath3000`. The CaseOps lossless tokenizer transform is from `romeerp`. SparseAttnGate is from the PR #1787 base. Treat anything novel here as a small re-organization of those ideas; treat the experiment data as a worked example of how those pieces compose at sub-leader scale.
