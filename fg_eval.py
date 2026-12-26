"""Anchored forced gap vs library gap on the final-evaluation BP-LSD cells (logs/supp/fg_*.pkl: all failures + 2% random). -> logs/supp/fg_eval.txt
Budget threshold for FG: failures counted exactly, successes by Horvitz-Thompson from the random stratum; LG and weight ranked on all shots."""
import pickle, numpy as np
from lib_study import cell, lg, rank, OWN
o = open('logs/supp/fg_eval.txt', 'w'); X = (.01, .02, .05)
def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
for c in ('72_x1_lsd', '108_x1_lsd', '144_x1_lsd'):
    D = cell(c); G = pickle.load(open(f'logs/supp/fg_{c}.pkl', 'rb')); idx = np.asarray(G['idx']); f = D['fail']; N, F = D['N'], f.sum(); g = np.full(N, np.nan); g[idx] = [r['fg'] for r in G['res']]
    fi = np.nonzero(f)[0]; assert not np.isnan(g[fi]).any(); s = idx[~f[idx]]; r = np.random.default_rng(1)
    def cf(a, b):
        v = np.concatenate([g[a], g[b]]); w = np.concatenate([np.ones(len(a)), np.full(len(b), (N - F) / len(b))]); wb = D['wb'][np.concatenate([a, b])]; u = np.lexsort((-wb, v)); cw = np.cumsum(w[u]); z = np.concatenate([[0], np.cumsum((u < len(a)))]); return np.array([z[np.searchsorted(cw, x * N, side='right')] for x in X]) / len(a)
    R = {'LG': rank(D, lg(D, pickle.load(open(OWN[c] + '.pkl', 'rb'))['lib'])[0]), 'weight': rank(D, -D['wb'])}; C = {n: np.array([k[fi] < round(x * N) for x in X]).T for n, k in R.items()}
    W = [r.integers(F, size=F) for _ in range(1000)]; B = np.array([cf(fi[a], s[r.integers(len(s), size=len(s))]) for a in W]); q = np.quantile(B, [.025, .975], 0)
    p(f'== {c}: fails {F}, random successes {len(s)}, FG {np.mean([x["t"] for x in G["res"]]):.1f} s/shot (loaded), no valid forced solution {np.isinf(g[idx]).mean():.1%}'); p('  FG    ' + '  '.join(f'{x:.0%}: {v:.1%} [{l:.0%},{h:.0%}]' for x, v, l, h in zip(X, cf(fi, s), *q)))
    for n, k in C.items(): d = np.quantile(np.array([k[a].mean(0) for a in W]) - B, [.025, .975], 0) * 100; p(f'  {n:6s}' + '  '.join(f'{x:.0%}: {v:.1%} (minus FG [{l:+.0f},{h:+.0f}])' for x, v, l, h in zip(X, k.mean(0), *d)))
