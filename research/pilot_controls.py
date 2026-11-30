import sys, time, itertools, random
sys.path.insert(0, 'research')
from basins import *
torch.manual_seed(0); random.seed(0)
vae, mlp = get_vae(), get_trained_mlp()
sets = [(d,) for d in range(10)]
rng = random.Random(0)
for k in (2, 3, 4):
    for _ in range(8):
        sets.append(tuple(sorted(rng.sample(range(10), k))))
f = make_fitness(vae, mlp, 2, output_masks(sets))
t = time.time()
res = basins(f, len(sets), restarts=48, iters=1200, tau=0.5)
print(f'time {time.time()-t:.0f}s')
with torch.no_grad():
    for s, r in zip(sets, res):
        cls = [mlp(vae.decode(r['peaks'][c])).argmax(1).tolist() for c in r['components']]
        comp_classes = [sorted(set(c)) for c in cls]
        print(f'true k={len(s)} set={s}  K={r["K"]}  peaks={len(r["peaks"])}  component digit-classes={comp_classes}')
