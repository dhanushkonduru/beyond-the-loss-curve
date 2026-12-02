# Figures

| File | Makes |
|---|---|
| `make_stat_figs.py` | Figs 2–4 (ten-seed behavioural scores, six membership attacks, relearning controls) from the values reported in the paper's tables |
| `make_drawio.py` | The six `.drawio` diagram files below |
| `Fig1_architecture.drawio` | Fig. 1, pipeline structure |
| `FigS1_workflow.drawio` … `FigS5_threat.drawio` | Supplementary Figs S1–S5 |

Open the `.drawio` files in draw.io (diagrams.net) to edit or export them. Export from the command line with:

```bash
drawio -x -f png -s 3 -o Fig1_architecture.png Fig1_architecture.drawio
```

All icons are simple line drawings defined in `make_drawio.py`; no third-party icon sets are used.
