"""Null model: do RANDOM directions in a layer's pre-activation space also give K=1?
If yes, K=1 for neurons says the response landscape is simple, not that the neuron basis is privileged."""
import sys, json
sys.path.insert(0, 'research')
from basins import *
vae, mlp = get_vae(), get_trained_mlp()
g = torch.Generator().manual_seed(1)
out = {}
for layer in (0, 1):
    R = torch.randn(64, 64, generator=g); R = R / R.norm(dim=1, keepdim=True)     # 64 random unit directions
    @torch.no_grad()
    def f(z, tid, R=R, layer=layer):
        pre = pre_activations(mlp, vae.decode(z))[layer]
        return (pre * R[tid]).sum(1)
    res = basins(f, 64)
    out[f'L{layer}'] = [{str(k): v for k, v in r['K'].items()} for r in res]
    for tau in (0.3, 0.5, 0.7):
        K = torch.tensor([r['K'][tau] for r in res])
        print(f'random directions L{layer} tau={tau}: K dist {torch.bincount(K).tolist()}  frac K=1 {(K == 1).float().mean():.2f}', flush=True)
# also: random directions in layer-1 POST-ReLU space (sparse, non-negative mixtures of neurons, closer to "superposed" readouts)
@torch.no_grad()
def fpost(z, tid, R=torch.rand(64, 64, generator=g)):
    h = F.relu(pre_activations(mlp, vae.decode(z))[1])
    return (h * R[tid]).sum(1)
res = basins(fpost, 64)
for tau in (0.3, 0.5, 0.7):
    K = torch.tensor([r['K'][tau] for r in res])
    print(f'random non-negative mixtures of L1 neurons tau={tau}: K dist {torch.bincount(K).tolist()}  frac K=1 {(K == 1).float().mean():.2f}')
out['L1_post_mix'] = [{str(k): v for k, v in r['K'].items()} for r in res]
json.dump(out, open('research/null_results.json', 'w'))
