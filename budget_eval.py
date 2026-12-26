"""Catch when the abort budget is a multiple of the number of failures (1x, 2x, 5x), not a fixed share of shots. Relay cells also get the iteration count when stored.
usage: budget_eval.py -> logs/review/budget.txt"""
import pickle, os, numpy as np, stim, lgq
from lib_study import cell, lg, OWN; from dem import dem_matrices
o = open('logs/review/budget.txt', 'w'); M = (1, 2, 5)
def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
def show(name, S, wb, f):
    N, F = len(f), f.sum(); fi = np.nonzero(f)[0]; W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 2000); C = {}
    p(f'== {name}: {N} shots, {F} fails ({F/N:.3%}; budgets ' + ' '.join(f'{m}x={m*F/N:.3%}' for m in M) + ')')
    for n, k in S.items(): r = np.empty(N, int); r[np.lexsort((-wb, k))] = np.arange(N); C[n] = np.array([r[fi] < m * F for m in M]).T
    for n, c in C.items():
        b = np.quantile(W @ (C['LG'].astype(int) - c.astype(int)) / F * 100, [.025, .975], 0); p(f'  {n:7s}' + '  '.join(f'{m}x: {v:.1%}' + ('' if n == 'LG' else f' (LG minus this [{l:+.0f},{h:+.0f}])') for m, v, l, h in zip(M, c.mean(0), *b)))
for c in OWN:
    D = cell(c); S = {'LG': lg(D, pickle.load(open(OWN[c] + '.pkl', 'rb'))['lib'])[0], 'weight': -D['wb']}
    if 'iters' in D['R'][0]: S['iters'] = -np.array([r['iters'] for r in D['R']], float)
    show('SI1000 ' + c, S, D['wb'], D['fail'])
for t, l in (('72_p001', 'lib72'), ('72_p002', 'lib72'), ('72_p003', 'lib72'), ('144_p004', 'lib144'), ('144_p005', 'lib144')):
    d = pickle.load(open(f'logs/uniform/{t}.pkl', 'rb')); H, L, q = dem_matrices(stim.Circuit.from_file(d['circuit'])); w = np.log((1 - q) / q); ok = d['ok']; c0 = np.concatenate([[0], np.cumsum(w[d['flat']])]); e = np.cumsum(d['len']); wb = (c0[e] - c0[e - d['len']])[ok]
    LG = lgq.batch(lgq.build([tuple(z) for z in pickle.load(open(f'logs/uniform/{l}.pkl', 'rb'))['lib']], w, H.shape[1]), [d['flat'][b - n:b].astype(np.int32) for b, n, k in zip(e, d['len'], ok) if k], reps=1)[0]; show('uniform ' + t, {'LG': LG, 'weight': -wb}, wb, d['fail'][ok])
