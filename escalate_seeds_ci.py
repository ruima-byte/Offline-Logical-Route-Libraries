"""Paired Poisson bootstrap over shots for net repaired (fixed - broken), from logs/escalate_relay/seeds_CELL.pkl -> seeds_CELL_ci.txt"""
import sys, pickle, numpy as np
from lib_study import cell
c = sys.argv[1]; d = pickle.load(open(f'logs/escalate_relay/seeds_{c}.pkl', 'rb')); D = cell(c); wb, R, f, sel, X, r = D['wb'], D['R'], d['fail'], d['sel'], d['X'], d['r']; N, F = len(f), f.sum(); W = np.random.default_rng(1).poisson(1, (4000, len(sel))); o = open(f'logs/escalate_relay/seeds_{c}_ci.txt', 'w')
def p(*x): print(*x); print(*x, file=o)
ci = lambda v: '[%+.0f,%+.0f]' % tuple(np.quantile(W @ v, [.025, .975]))
for nm, idx in (('best of base+10 seeds', range(10)), ('stop_nconv 50', [len(X[0]) - 1])):
    v = np.zeros(len(sel), int)
    for j, (g, x) in enumerate(zip(sel, X)):
        b = min((x[i] for i in idx), key=lambda y: y[0])
        if b[0] < wb[g] - 1e-4: v[j] = int(f[g]) - int(b[1] != tuple(R[g]['true']))
    for m, B in (('2x', 2 * F), ('1%', round(.01 * N))):
        n = {k: v * (q[sel] < B) for k, q in r.items()}; p(nm, m, ' | '.join(f'{k}: net {x.sum()} {ci(x)}' for k, x in n.items()), '| LG-weight', ci(n['library gap'] - n['weight']), '| LG-iter', ci(n['library gap'] - n['iterations']), '| union-LG', ci(n['union'] - n['library gap']))
