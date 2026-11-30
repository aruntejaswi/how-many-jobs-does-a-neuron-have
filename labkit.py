"""Shared helpers for the interpretability labs: data, a small network, training, and plotting.

You don't need to read this file to do the labs. Everything interesting happens in the notebooks;
this just keeps them short.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"


def load_mnist():
    """MNIST handwritten digits as flat tensors: x is (N, 784) with pixels in [0, 1], y is (N,) labels 0-9."""
    def flat(ds):
        return ds.data.float().div(255).view(-1, 784), ds.targets

    train_x, train_y = flat(datasets.MNIST(DATA_DIR, train=True, download=True))
    test_x, test_y = flat(datasets.MNIST(DATA_DIR, train=False, download=True))
    return train_x, train_y, test_x, test_y


class MLP(nn.Module):
    """A plain multi-layer perceptron. sizes=(784, 64, 64, 10) means two hidden layers of 64 neurons each."""

    def __init__(self, sizes=(784, 64, 64, 10)):
        super().__init__()
        self.sizes = tuple(sizes)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))

    def forward(self, x, return_acts=False):
        acts = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                acts.append(x)
        return (x, acts) if return_acts else x


def train(model, x, y, epochs=3, lr=1e-3, batch_size=128, seed=0, verbose=True):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        perm = torch.randperm(len(x), generator=gen)
        for i in range(0, len(x), batch_size):
            idx = perm[i:i + batch_size]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if verbose:
            print(f"epoch {epoch + 1}/{epochs}  loss {loss.item():.3f}")
    return model


@torch.no_grad()
def accuracy(model, x, y):
    return (model(x).argmax(1) == y).float().mean().item()


@torch.no_grad()
def hidden_activations(model, x):
    """List with one (N, width) tensor per hidden layer."""
    return model(x, return_acts=True)[1]


def class_profile(acts, y):
    """(neurons, 10) table: the average activation of each neuron on each digit class."""
    return torch.stack([acts[y == c].mean(0) for c in range(10)], dim=1)


def get_trained_mlp(sizes=(784, 64, 64, 10), epochs=3, seed=0, verbose=True):
    """Train once, then reuse the saved weights so every lab looks at the same network."""
    path = MODEL_DIR / ("mlp_" + "-".join(map(str, sizes)) + f"_e{epochs}_s{seed}.pt")
    torch.manual_seed(seed)
    model = MLP(sizes)
    if path.exists():
        model.load_state_dict(torch.load(path))
    else:
        train_x, train_y, _, _ = load_mnist()
        train(model, train_x, train_y, epochs=epochs, seed=seed, verbose=verbose)
        MODEL_DIR.mkdir(exist_ok=True)
        torch.save(model.state_dict(), path)
    return model.eval()


def show_images(images, titles=None, ncols=8, size=1.3, signed=False, suptitle=None):
    """Plot a grid of 28x28 images. signed=True colours weights: red = positive, blue = negative."""
    images = [np.asarray(im, dtype=float).reshape(28, 28) for im in images]
    nrows = int(np.ceil(len(images) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * (1.2 if titles else 1)),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (ax, im) in enumerate(zip(axes.flat, images)):
        if signed:
            v = np.abs(im).max() or 1
            ax.imshow(im, cmap="bwr", vmin=-v, vmax=v)
        else:
            ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        if titles:
            ax.set_title(titles[i], fontsize=8)
    if suptitle:
        fig.suptitle(suptitle)
    plt.tight_layout()
    plt.show()
