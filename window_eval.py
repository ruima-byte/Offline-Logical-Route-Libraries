"""Evaluate the streaming library gap on sliding-window decodes. usage: window_eval.py RUN.pkl LIB.pkl OUT.txt"""
import sys, pickle, time, numpy as np, lgq
from window import long_circuit, model, windows
from overlap_eval import rk
d = pickle.load(open(sys.argv[1], 'rb')); R, r = d['R'], d['res']; Z = [tuple(z) for z in pickle.load(open(sys.argv[2], 'rb'))['lib']]; c = long_circuit(R); K, q, X = model(c); w = np.log((1 - q) / q); V = windows(K, X, R, d['W'], d['C']); o = open(sys.argv[3], 'w')
def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
ok = np.array([x[1] for x in r]); f = np.array([x[2] for x in r])[ok]; r = [x for x in r if x[1]]; N, F = len(r), int(f.sum()); sup = [x[0] for x in r]; wb = np.array([w[s].sum() for s in sup]); it = np.array([x[3] for x in r], float); tm = np.array([x[4] for x in r]) * 1e3
full, _, tq = lgq.batch(lgq.build(Z, w, len(K)), sup, reps=1); cw = np.zeros(len(K), int)
for k, (_, com, _) in enumerate(V): cw[com] = k
zk = np.array([max(cw[list(z)]) for z in Z]); S = np.full((N, len(V)), np.inf); tw = []
for k in range(len(V)):
    y = [z for z, a in zip(Z, zk) if a == k]
    if y: S[:, k], _, t = lgq.batch(lgq.build(y, w, len(K)), [s[cw[s] <= k] for s in sup], reps=1); tw.append(t)
run = np.minimum.accumulate(S, 1); assert np.allclose(run[:, -1], full), 'streaming LG differs from whole-block LG'
p(f'== {d["dec"]} {R} rounds, window {d["W"]}, commit {d["C"]}: {len(ok)} shots, syndrome not matched {(~ok).sum()}; matched {N}, fails {F} ({F/N:.3%}); {len(Z)} routes; streaming LG equals whole-block LG on every shot')
p(f'  per window: decode ms mean {tm.mean():.1f} p50 {np.median(tm):.1f} p99 {np.quantile(tm, .99):.1f}; query us mean {np.mean(tw)/1e3:.2f} p99 {np.quantile(np.concatenate(tw), .99)/1e3:.2f} (whole block {tq.mean()/1e3:.2f})')
if F < 5: sys.exit()
k = {'library gap': rk(full, wb), 'weight': rk(-wb, wb)}
if d['dec'] == 'relay': k['iterations sum'] = rk(-it.sum(1), wb); k['iterations max'] = rk(-it.max(1), wb); k['union (gap, sum)'] = rk(np.minimum(k['library gap'], k['iterations sum']).astype(float), wb)
B = [F, 2 * F, 5 * F, round(.01 * N), round(.05 * N)]; fi = np.nonzero(f)[0]; C = {n: np.array([a[fi] < b for b in B]).T for n, a in k.items()}; W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 4000); p('  budgets 1x 2x 5x 1% 5%')
for n, a in C.items(): lo, hi = np.quantile(W @ (C['library gap'].astype(int) - a.astype(int)) / F * 100, [.025, .975], 0); p(f'  {n:18s}' + ' '.join(f'{v:6.1%}' for v in a.mean(0)) + ('' if n == 'library gap' else '   gap minus this ' + ' '.join(f'[{x:+.0f},{y:+.0f}]' for x, y in zip(lo, hi))))
b = 2 * F; th = np.sort(full)[b - 1]; hit = run[f] <= th; g = hit[:, -1]; first = hit[g].argmax(1); done = np.array([min(R, (j + 1) * d['C']) if j < len(V) - 1 else R for j in range(len(V))]); seen = np.array([min(R, j * d['C'] + d['W']) for j in range(len(V))])
p(f'  threshold at 2x budget ({th:.2f}): {g.sum()} caught failures cross it after {np.mean(seen[first]):.1f} of {R} rounds received on average (median {np.median(seen[first]):.0f}); {np.mean(first < len(V) - 1):.0%} before the last window')
