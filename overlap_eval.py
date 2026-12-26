"""Do the library gap and Relay-BP's iteration count catch the same failures?  Split at equal budget, and a parameter-free union (rank = min of the two ranks, same total budget).
usage: overlap_eval.py CELL...  (72_x1_relay, 72_x1.5_relay from logs/final; u72_p001.. from logs/uniform, needs iters) -> logs/review/overlap_{CELL}.txt"""
import sys, pickle, numpy as np, stim, lgq
from dem import dem_matrices
U = 'logs/uniform/'; lb = lambda f: set(map(tuple, pickle.load(open(f, 'rb'))['lib']))
def rk(k, wb): r = np.empty(len(k), int); r[np.lexsort((-wb, k))] = np.arange(len(k)); return r
for c in (sys.argv[1:] if __name__ == "__main__" else []):
    if c[0] == 'u':
        d = pickle.load(open(U + c[1:] + '.pkl', 'rb')); H, L, q = dem_matrices(stim.Circuit.from_file(d['circuit'])); w = np.log((1 - q) / q); ok = d['ok']; c0 = np.concatenate([[0], np.cumsum(w[d['flat']])]); e = np.cumsum(d['len']); wb = (c0[e] - c0[e - d['len']])[ok]; f = d['fail'][ok]; it = d['iters'][ok].astype(float)
        sup = [d['flat'][b - n:b].astype(np.int32) for b, n, k in zip(e, d['len'], ok) if k]; Z = lb(U + 'lib72.pkl') if c[1:3] == '72' else lb(U + 'lib144_big.pkl') | lb(U + 'lib144_enumT1K12.pkl')
    else:
        from lib_study import cell, OWN; D = cell(c); w, wb, f, sup, H = D['w'], D['wb'], D['fail'], D['sups'], D['H']; it = np.array([r['iters'] for r in D['R']], float); Z = lb(OWN[c] + '.pkl')
    LG = lgq.batch(lgq.build(sorted(Z), w, H.shape[1]), sup, reps=1)[0]; a, b = rk(LG, wb), rk(-it, wb); u = rk(np.minimum(a, b).astype(float), wb); N, F = len(f), f.sum(); fi = np.nonzero(f)[0]; W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 4000); o = open(f'logs/review/overlap_{c}.txt', 'w')
    def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
    p(f'== {c}: {N} shots, {F} fails')
    for n, B in (('2x', 2 * F), ('5x', 5 * F), ('1%', round(.01 * N))):
        A, I, X = (x[fi] < B for x in (a, b, u)); s = ''
        for nm, y in (('LG', A), ('it', I)): lo, hi = np.quantile(W @ (X.astype(int) - y.astype(int)) / F * 100, [.025, .975]); s += f' union-{nm} [{lo:+.0f},{hi:+.0f}]'
        p(f'  {n}: both {(A&I).mean():.1%}  only LG {(A&~I).mean():.1%}  only iterations {(~A&I).mean():.1%}  neither {(~A&~I).mean():.1%} | LG {A.mean():.1%} it {I.mean():.1%} union at same budget {X.mean():.1%}{s}')
