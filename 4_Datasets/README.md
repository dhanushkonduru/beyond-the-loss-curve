# Data

## `who_benchmark/`

The benchmark used in the main study, built by `2_Source code/pipeline/generate_dataset.py` from the WHO Global Health Observatory: 100 countries, five indicators each, four question–answer phrasings per indicator (2,000 trained pairs).

| File | Contents |
|---|---|
| `retain.json` | 80 countries (1,600 pairs), kept |
| `forget.json` | 20 countries (400 pairs), deleted |
| `heldout.json` | 20 countries (400 pairs), never trained; non-members for membership attacks |
| `full.json` | Retain and forget sets together (training corpus) |
| `entities.json` | Structured field values of every country, used for leak detection |

## `who_sync_releases/`

Two successive annual WHO releases of national immunisation coverage, used for the dataset-update experiment (Supplementary Table S9). `diff.json` lists records added, withdrawn and common between the releases.
