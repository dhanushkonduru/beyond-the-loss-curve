# Beyond the Loss Curve

Code, data and results for the article **"Behavioural and adversarial verification shows that unlearned small language models still hold recoverable deleted records"** by Dhanush Konduru, M. Rajasekhara Babu and M. Nirmala (Vellore Institute of Technology), submitted to *Scientific Reports*.

The study adds a verification stage to a machine-unlearning pipeline. Each deleted record is questioned with several prompts, the edited model is attacked with membership inference and a short fine-tuning (relearning) attack, and every result is compared with a reference model retrained without the deleted data.

## What is here

| Folder | Contents |
|---|---|
| [`code/`](code/) | The full pipeline: dataset construction, model, training, three unlearning objectives (gradient ascent, gradient difference, NPO), reference model, behavioural assessment, membership inference and relearning attacks, sequential deletion, versioned-data synchronisation, and the seed summary script |
| [`data/`](data/) | The WHO benchmark (retain, forget and held-out splits) and the two WHO releases used for the synchronisation experiment |
| [`results/original_three_seeds/`](results/original_three_seeds/) | Logs and result files of the original study (seeds 42–44), reported in Supplementary Table S4 |
| [`figures/`](figures/) | Scripts that draw Figs 2–4 and editable draw.io sources for Fig. 1 and Supplementary Figs S1–S5 |

The per-seed outputs of the ten-seed replication (seeds 42–51) and of the later experiments (extended prompt battery, six membership attacks, relearning controls, matched learning-rate grid, Pythia and TOFU runs) are available from the corresponding author on reasonable request.

## Running the pipeline

```bash
cd code
pip install -r requirements.txt
python generate_dataset.py      # builds data/who/ from the WHO Global Health Observatory
EPOCHS=15 python train.py       # trains the 51M-parameter model to memorise the records
bash run_pipeline.sh            # unlearning (3 objectives), reference model, assessment, attacks
bash run_multiseed.sh           # repeats the pipeline over several seeds
python aggregate_seeds.py       # mean and s.d. over seeds (RESULTS=../results/original_three_seeds for the stored run)
```

Scripts write `data/who/`, `checkpoints/` and `results/` inside `code/`. To use the exact files from the study instead of rebuilding them, copy `data/who_benchmark/*` to `code/data/who/` before training.

Seeded runs on the Apple MPS backend are not bit-identical, and running several GPU jobs at once corrupted some optimisation runs. Run jobs one at a time; relearning attacks are deterministic on the CPU.

## Data source

National immunisation coverage and tuberculosis incidence indicators from the World Health Organization Global Health Observatory (<https://www.who.int/data/gho>), retrieved through the public API at <https://ghoapi.azureedge.net/api>: WHS4_544 (MCV1), WHS4_100 (DTP3), WHS4_129 (Pol3), WHS4_543 (BCG) and MDG_0000000020 (tuberculosis incidence per 100,000). These are aggregate national statistics; no personal data are used.

## Contact

M. Rajasekhara Babu, mrajasekharababu@vit.ac.in
