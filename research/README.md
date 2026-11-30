# How many jobs does a neuron have? (EC-DL term project)

A label-free polysemanticity probe: many ES(1+1) 1/5-rule climbers maximize a neuron's activation over a
digit-like search space (40 principal components of MNIST), and the hill-valley test counts separate peaks.

## Files

| File | What it does |
|---|---|
| `es1115.py` | ES(1+1) with the windowed 1/5 rule, ported from the course's HW3 `es1115`, plus a batched version |
| `ga.py` | Binary GA ported from HW4 |
| `probe.py` | Search space, climbing, hill-valley job counting (straight and bent paths) |
| `planted.py` | Keras networks with planted 1/2/3-job neurons (ground truth) |
| `validate.py` | Probe vs gradient ascent, label count and top-100 clustering on planted neurons |
| `hpo.py` | Course comparison table: baseline, KerasTuner Random/Hyperband/Bayesian, ES(1+1) 1/5, GA |
| `study.py` | `width` sweep, `control` (vary one layer's width), `hpo` (probe the HPO-selected networks) |
| `make_figures.py` | Every table and figure in `../paper/figures/` from the saved runs |
| `make_dataset_figure.py` | Fig. 1 of the draft paper: MNIST samples, 40-PC reconstructions, search-space samples |
| `rerun_ga.py` | Reruns only the GA rows of the HPO table (after the Nov 2 course fixes to `ga.py`) |
| `test_es1115.py`, `test_probe.py` | Unit and sanity checks |

## Reproduce (CPU, about 30 minutes in total)

```bash
uv run python test_es1115.py && uv run python test_probe.py
uv run python planted.py && uv run python validate.py
uv run python hpo.py
uv run python study.py width && uv run python study.py control && uv run python study.py hpo
uv run python make_figures.py
```

Results land in `runs/`; the paper is `../paper/main.tex` (tables are `\input` from `../paper/figures/`).
