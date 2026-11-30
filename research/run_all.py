"""Pilot: controls (single digits, planted ORs incl. all 45 pairs) and real neurons (64-64 MLP, squeeze widths)."""
import sys, time, json, itertools
sys.path.insert(0, 'research')
from basins import *
from labkit import hidden_activations, class_profile
vae = get_vae()
_, _, tx, ty = load_mnist()
OUT = {}
def classes_of(mlp, peaks):
    with torch.no_grad(): return mlp(vae.decode(peaks)).argmax(1).tolist() if len(peaks) else []

# ---- controls on the 64-64 MLP output layer: singles + all 45 pairs
mlp = get_trained_mlp()
sets = [(d,) for d in range(10)] + list(itertools.combinations(range(10), 2))
t = time.time(); res = basins(make_fitness(vae, mlp, 2, output_masks(sets)), len(sets))
print(f'controls {time.time()-t:.0f}s', flush=True)
with torch.no_grad():
    probs = F.softmax(mlp(tx), 1)
conf = torch.zeros(10, 10)    # symmetric confusability: mean prob mass a test digit of class a gives to class b
for a in range(10):
    conf[a] = probs[ty == a].mean(0)
conf = (conf + conf.T) / 2
OUT['controls'] = [dict(set=list(s), K={str(k): v for k, v in r['K'].items()},
                        comp_classes=[sorted(set(classes_of(mlp, r['peaks'][c]))) for c in r['components'][0.5]],
                        confusability=(conf[s[0], s[1]].item() if len(s) == 2 else None)) for s, r in zip(sets, res)]

# ---- real neurons
def neuron_run(name, mlp, layer, width):
    masks = torch.eye(width, dtype=torch.bool)
    t = time.time(); res = basins(make_fitness(vae, mlp, layer, masks), width)
    acts = hidden_activations(mlp, tx)[layer]
    prof = class_profile(acts, ty)
    rows = []
    for n, r in enumerate(res):
        mx = prof[n].max().item()
        label_count = int((prof[n] >= 0.5 * mx).sum()) if mx > 0 else 0
        rows.append(dict(neuron=n, dead=bool(acts[:, n].max() <= 0), fmax=r['fmax'], K={str(k): v for k, v in r['K'].items()},
                         label_count=label_count,
                         comp_classes=[sorted(set(classes_of(mlp, r['peaks'][c]))) for c in r['components'][0.5]]))
    print(f'{name}: {time.time()-t:.0f}s', flush=True)
    return rows
OUT['mlp64'] = {f'L{L}': neuron_run(f'mlp64 L{L}', mlp, L, 64) for L in (0, 1)}
OUT['squeeze'] = {}
for k in (64, 16, 8, 4, 2):
    OUT['squeeze'][str(k)] = neuron_run(f'squeeze {k}', get_trained_mlp(sizes=(784, k, 10), verbose=False), 0, k)
json.dump(OUT, open('research/pilot_results.json', 'w'), indent=1)
print('saved')
