"""Fresh-seed test of a BP-LSD-learned library for Relay-BP on the HGP code (log 7t) -> logs/hgp/confirm_relay.txt"""
import pickle, numpy as np, stim, lgq
from dem import dem_matrices
from overlap_eval import rk
d = pickle.load(open('logs/hgp/confirm_relay.pkl', 'rb')); H, L, q = dem_matrices(stim.Circuit.from_file(d['circuit'])); w = np.log((1 - q) / q); ok = d['ok']; e = np.cumsum(d['len']); c0 = np.concatenate([[0], np.cumsum(w[d['flat']])]); wb = (c0[e] - c0[e - d['len']])[ok]; f = d['fail'][ok]; N, F = len(f), int(f.sum()); fi = np.nonzero(f)[0]
sup = [d['flat'][b - n:b].astype(np.int32) for b, n, k in zip(e, d['len'], ok) if k]; o = open('logs/hgp/confirm_relay.txt', 'w'); W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 4000); B = [F, 2 * F, 5 * F, round(.01 * N), round(.05 * N)]; r = {'weight': rk(-wb, wb), 'iterations': rk(-d['iters'][ok].astype(float), wb)}
def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
for n, k in (('A lsd-learned', 'lsd_1264'), ('B relay-learned', 'relay_all'), ('A+B', 'union')): r[n] = rk(lgq.batch(lgq.build([tuple(z) for z in pickle.load(open(f'logs/hgp/lib_{k}.pkl', 'rb'))['lib']], w, H.shape[1]), sup, reps=1)[0], wb)
r['A with iterations'] = rk(np.minimum(r['A lsd-learned'], r['iterations']).astype(float), wb); C = {n: np.array([k[fi] < b for b in B]).T for n, k in r.items()}
p(f'{len(ok)} shots, not converged {(~ok).sum()} (fail {d["fail"][~ok].sum()}); converged {N}, fails {F}; budgets 1x 2x 5x 1% 5%')
for n, c in C.items(): p(f'  {n:18s}' + ' '.join(f'{v:6.1%}' for v in c.mean(0)))
for x, y in (('A lsd-learned', 'B relay-learned'), ('A lsd-learned', 'iterations'), ('A lsd-learned', 'weight'), ('A with iterations', 'A lsd-learned'), ('A with iterations', 'iterations')): lo, hi = np.quantile(W @ (C[x].astype(int) - C[y].astype(int)) / F * 100, [.025, .975], 0); p(f'  {x} - {y}: ' + ' '.join(f'[{a:+.1f},{b:+.1f}]' for a, b in zip(lo, hi)))
