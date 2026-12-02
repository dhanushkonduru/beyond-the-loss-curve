# Source code

## `pipeline/`

The full framework. Run every script from inside this folder; they write `data/who/`, `checkpoints/` and `results/` here.

| Script | Role |
|---|---|
| `generate_dataset.py`, `data.py` | Build the WHO benchmark and load it |
| `model.py`, `train.py` | The 51M-parameter decoder-only transformer and its training |
| `unlearn_ga.py`, `unlearn_gd.py`, `unlearn_npo.py` | Gradient ascent, gradient difference and NPO, each under the retain-set monitor with rollback |
| `oracle.py` | The reference model, trained on the retain set only |
| `audit.py` | Multi-prompt behavioural assessment and per-record verdicts |
| `attack_mia.py`, `attack_relearn.py` | Membership inference and relearning attacks |
| `compare.py`, `sweep.py`, `sequential.py` | Method comparison, learning-rate sweep, sequential deletion |
| `sync_fetch.py`, `sync.py`, `demo.py` | Fetch two WHO releases and run one learn/unlearn update cycle |
| `verify_deletion.py` | A short live check: one deleted and one retained record, before and after unlearning |
| `run_pipeline.sh`, `run_multiseed.sh` | Run the whole study once, or over several seeds |
| `aggregate_seeds.py` | Mean and s.d. over seeds (`RESULTS=../../5_Any\ other/results_and_metrics` re-summarises the stored run) |
| `figures.py` | Figures from the original three-seed run |

To train on the exact files used in the study, copy `../../4_Datasets/who_benchmark/*` to `data/who/` before training.

Seeded runs on the Apple MPS backend are not bit-identical, and running several GPU jobs at once corrupted some optimisation runs, so run jobs one at a time. Relearning attacks are deterministic on the CPU.

## `paper_figures/`

Scripts for Figures 2–4 (`make_stat_figs.py`) and editable draw.io sources for Figure 1 and Supplementary Figures S1–S5 (`make_drawio.py` and the `.drawio` files). See `README_figures.md`.
