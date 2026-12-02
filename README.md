# Beyond the Loss Curve

**Behavioural and adversarial verification shows that unlearned small language models still hold recoverable deleted records**

Dhanush Konduru, M. Rajasekhara Babu and M. Nirmala, Vellore Institute of Technology. Submitted to *Scientific Reports*.

The study adds a verification stage to a machine-unlearning pipeline. Each deleted record is questioned with several prompts, the edited model is attacked with six membership inference attacks and a short fine-tuning (relearning) attack, and every result is compared with a reference model retrained without the deleted data.

## Folders

| Folder | Contents |
|---|---|
| [`0_Manuscript/`](0_Manuscript/) | The manuscript and the Supplementary Information (Word and PDF) |
| [`1_Diagrams/`](1_Diagrams/) | Figures 1–4 and Supplementary Figures S1–S5 |
| [`2_Source code/`](2_Source%20code/) | The full pipeline and the scripts and draw.io sources that make the figures |
| [`3_Execution videos/`](3_Execution%20videos/) | Terminal recordings of the code, a live run and the results of the earlier version |
| [`4_Datasets/`](4_Datasets/) | The WHO benchmark and the two WHO releases used for the dataset update |
| [`5_Any other/`](5_Any%20other/) | Logs and result files of the original three-seed study |

Each folder has its own `README.md`.

## Main results (ten seeds)

| | Gradient ascent | Gradient difference | NPO | Retrained reference |
|---|---|---|---|---|
| Trustworthiness score (mean ± s.d.) | 0.224 ± 0.162 | 0.329 ± 0.212 | 0.569 ± 0.128 | – |
| Recall of unexposed deleted values after a 100-step relearning attack | 0.79 | 0.85 | 0.67 | 0.02 |

Scores varied widely between seeds, and no method stayed first once learning rates were matched. All three methods remained recoverable: brief fine-tuning on three deleted records restored the exact values of the other deleted records, which the retrained reference could not do.

The per-seed outputs of the ten-seed replication and of the later experiments (extended prompt battery, six membership attacks, relearning controls, matched learning-rate grid, Pythia and TOFU runs) are available from the corresponding author on reasonable request.

## Quick start

```bash
cd "2_Source code/pipeline"
pip install -r requirements.txt
python generate_dataset.py      # builds data/who/ from the WHO Global Health Observatory
EPOCHS=15 python train.py       # trains the 51M-parameter model to memorise the records
bash run_pipeline.sh            # unlearning (3 objectives), reference model, assessment, attacks
bash run_multiseed.sh           # repeats the pipeline over several seeds
python aggregate_seeds.py       # mean and s.d. over seeds
```

## Data availability

All source data are real: national immunisation coverage and tuberculosis incidence indicators from the World Health Organization Global Health Observatory (<https://www.who.int/data/gho>), retrieved through the public API at <https://ghoapi.azureedge.net/api>. They are aggregate national statistics; no personal data are used.

## Contact

M. Rajasekhara Babu, mrajasekharababu@vit.ac.in
