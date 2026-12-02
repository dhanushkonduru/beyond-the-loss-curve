# Results of the original study

`results_and_metrics/` holds every log and result file from the original three-seed study (seeds 42–44): training logs, the behavioural assessment for each unlearning objective, the membership inference and relearning attacks, the learning-rate sweep, sequential deletion, the WHO update cycle, and the per-seed files in `seeds/` with their summary in `seeds_summary.txt`.

These values are reported in Supplementary Table S4. Re-running the same seeds on the same machine did not reproduce them exactly, because seeded runs on the Apple MPS backend are not bit-identical; the article's conclusions rest on the ten-seed replication.
