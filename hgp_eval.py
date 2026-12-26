"""HGP evaluation (log 7s). usage: hgp_eval.py {lsd|relay} -> logs/hgp/eval_{dec}.txt"""
import sys, pickle, numpy as np, stim, lgq
from dem import dem_matrices
from overlap_eval import rk
t = sys.argv[1]; d = pickle.load(open(f'logs/hgp/test_{t}.pkl', 'rb')); H, L, q = dem_matrices(stim.Circuit.from_file(d['circuit'])); w = np.log((1 - q) / q); ok = d['ok']; e = np.cumsum(d['len']); c0 = np.concatenate([[0], np.cumsum(w[d['flat']])]); wb = (c0[e] - c0[e - d['len']])[ok]; f = d['fail'][ok]; N, F = len(f), int(f.sum()); fi = np.nonzero(f)[0]
sup = [d['flat'][b - n:b].astype(np.int32) for b, n, k in zip(e, d['len'], ok) if k]; o = open(f'logs/hgp/eval_{t}.txt', 'w'); W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 4000); B = [F, 2 * F, 5 * F, round(.01 * N), round(.05 * N)]; C = {}
def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
def add(n, k, note=''): r = k if k.dtype.kind == 'i' else rk(k, wb); C[n] = np.array([r[fi] < b for b in B]).T; p(f'  {n:16s}' + ' '.join(f'{v:6.1%}' for v in C[n].mean(0)) + note); return r
p(f'== HGP [[225,9,6]] {t}: {len(ok)} shots, not converged {(~ok).sum()} (fail {d["fail"][~ok].sum()}); converged {N}, fails {F} ({F/N:.4%}); budgets 1x 2x 5x 1% 5%'); add('weight', -wb); it = add('iterations', -d['iters'][ok].astype(float)) if t == 'relay' else None
for k in ('30', '100', '300', 'all'):
    try: Z = pickle.load(open(f'logs/hgp/lib_{t}_{k}.pkl', 'rb'))
    except FileNotFoundError: continue
    LG, _, tm = lgq.batch(lgq.build([tuple(z) for z in Z['lib']], w, H.shape[1]), sup, reps=1); l = np.array([len(z) for z in Z['base']]); r = add('LG k=' + k, LG, f'  base {len(l)} (len min {l.min()} median {np.median(l):.0f}) -> {len(Z["lib"])} routes, {tm.mean()/1e3:.2f} us')
if it is not None: add('union', rk(np.minimum(r, it).astype(float), wb))
for x, y in [('LG k=all', 'weight')] + ([('LG k=all', 'iterations'), ('union', 'LG k=all')] if it is not None else []): lo, hi = np.quantile(W @ (C[x].astype(int) - C[y].astype(int)) / F * 100, [.025, .975], 0); p(f'  {x} - {y}: ' + ' '.join(f'[{a:+.1f},{b:+.1f}]' for a, b in zip(lo, hi)))
p('  LG<0:', (LG < -1e-9).sum(), 'shots', f[LG < -1e-9].sum(), 'fails; LG=0:', (abs(LG) < 1e-9).sum(), 'shots', f[abs(LG) < 1e-9].sum(), 'fails')
