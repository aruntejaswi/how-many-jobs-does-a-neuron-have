# How Many Jobs Does a Neuron Have?

**Counting a neuron's activation peaks with evolution strategies.** This is a term project for MCS 5993 (Evolutionary Computation and Deep Learning) at Lawrence Technological University, Fall 2026. The faculty advisor is Prof. Chan-Jin Chung.

A neuron that fires for several digits might have several jobs, or one job that class labels describe badly. This project counts a neuron's jobs **without using labels**:

1. Many independent ES(1+1) climbers using Rechenberg's 1/5 success rule search a space of digit-like images. The space is the first 40 principal components of MNIST. Each climber looks for the image that makes one neuron fire hardest.
2. The hill-valley test merges peaks that have no valley between them. Each peak that remains counts as one job.
3. The probe is validated on networks with *planted* neurons, whose number of jobs is known.

The course requires an HPO comparison on MNIST multilayer perceptrons. It covers KerasTuner (Random, Hyperband, Bayesian), ES(1+1) with the 1/5 rule, and a binary GA.

## Results so far

| | |
|---|---|
| Exact job count on 60 planted neurons | 67% (88% of planted digits found) |
| Look-alike digit pairs, such as {4, 9} | counted as one job in all 10 cases (the label count gives two) |
| Ordinary neurons whose label count overstates their jobs | 87% |
| Multi-job neurons, as hidden width shrinks from 128 to 8 | 33% → 5% |

HPO comparison (mean of 3 seeds, 40 trained models per run):

| Method | Test acc. (%) | Params | Fitness |
|---|---|---|---|
| Baseline 784-64-64-10 | 94.70 ± 0.26 | 55,050 | 0.0627 |
| KerasTuner Random | 95.32 ± 0.52 | 66,487 | 0.0569 |
| KerasTuner Hyperband | 95.23 ± 0.42 | 54,243 | 0.0576 |
| KerasTuner Bayesian | 95.46 ± 0.31 | 66,633 | 0.0563 |
| ES(1+1), 1/5 rule | 95.48 ± 0.27 | 52,192 | 0.0530 |
| Binary GA | 95.71 ± 0.29 | 53,005 | 0.0498 |

## Layout

- `research/` holds the project code. Its [README](research/README.md) lists every script and how to reproduce every result, in about 30 minutes on a laptop CPU.
- `research/runs/` holds the saved results and logs behind every table and figure.
- `paper/` holds the LaTeX paper and the generated tables and figures.
- `labkit.py` holds shared helpers: MNIST loading and the small network.
- `01`–`05_*.ipynb`, `app/` and `models/` are the hands-on interpretability labs that led to the project. See [LABS.md](LABS.md).

## Run

```bash
uv sync
cd research
uv run python test_es1115.py && uv run python test_probe.py
uv run python planted.py && uv run python validate.py
uv run python hpo.py
uv run python study.py width && uv run python study.py control && uv run python study.py hpo
uv run python make_figures.py
```

MNIST downloads automatically into `data/` on the first run.

## Take-home Assignment Disclaimer

* Author Name: Arun Tejaswi
* Computing Platform: Laptop CPU (Apple M5)
* Work Ownership: This work is my own. It is not a copy from someone (Yes/No): Yes
* GenAI Assistance: Percentage of code generated with AI tools: 90% (If greater than 0%, briefly describe how AI was used: Propose code snippets and verify syntax)
* Understanding: I understand every part of this code (Yes/No): Yes
* Confidence: I am confident that I can modify, adapt, and extend this code on my own (Yes/No): Yes
