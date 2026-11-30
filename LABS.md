# Neural network interpretability labs

Hands-on companion to Nick Cammarata's essay **"Neural Networks Are Already Clean"**
(https://already-clean.goodfire.com). Small enough to run on a laptop CPU in seconds.

## Run it

```bash
uv run jupyter lab
```

Open the notebooks in order. Each one has the outputs already saved, so you can read first and re-run after.
Look for **"Predict first"** prompts: write down a guess *before* running the cell. Being wrong is where the learning happens.

## Learning path

Alternate between doing and reading. Each lab gives you the concept *before* you meet it in the essay.

| Step | Do | Then read in the essay |
|---|---|---|
| 1 | `01_meet_your_neurons`: train a digit classifier, inspect neurons with three "microscopes" | *The Short Version*, *Cars and Animals* |
| 2 | `02_when_the_microscope_lies`: feature visualization, naive vs regularized | *A History of Microscope Errors* |
| 3 | `03_superposition_toy_model`: watch 5 features squeeze into 2 neurons | *Recursive Generalization*, *Superposition* |
| 4 | `04_the_squeeze_test`: shrink a layer and ask whether neurons get coarser or superposed | *Superposition of the Gaps*, *Exploring Image Models* |
| 5 | — | *Language Models*, *Zooming Out*, then the appendix on *Toy Models of Superposition* |

Each lab ends with **Check yourself** questions. Answer them from memory the next day, not right after.

## Files

- `labkit.py`: shared helpers (data loading, the small network, training, plotting)
- `data/`: MNIST, downloaded automatically
- `models/`: trained networks, cached so every lab examines the same one

## Where to go next

Once these feel easy, the same questions scale up to real models:
- **TransformerLens**: inspect neurons and attention in GPT-2-sized language models
- **Neuronpedia**: browse neurons and SAE features of real models in the browser
- Anthropic's *Toy Models of Superposition* (2022) and *Towards Monosemanticity* (2023): the papers the essay is arguing with
