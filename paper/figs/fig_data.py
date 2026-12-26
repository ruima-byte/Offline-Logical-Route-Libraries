"""Curves behind fig_budget and counts behind fig_calib, from the final evaluation. usage (from qec_maxsat_gap/): fig_data.py CELL -> paper/figs/data/CELL.json"""
import sys, json, pickle, numpy as np, stim
from lib_study import cell, lg, OWN; from overlap_eval import rk
c = sys.argv[1]; D = cell(c); C = stim.Circuit.from_file(pickle.load(open(f'logs/final/{c}.pkl', 'rb'))['args']['circuit']); co = C.get_detector_coordinates(); z = np.array([co[i][3] for i in range(C.num_detectors)]) >= 3
rel = D['H'][z].any(0) | D['L'].any(0); w, f, wb = D['w'], D['fail'], D['wb']; N, F = len(f), int(f.sum()); zw = np.array([w[s][rel[s]].sum() for s in D['sups']]); LG = lg(D, pickle.load(open(OWN[c] + '.pkl', 'rb'))['lib'])[0]
b = np.logspace(-1, 1, 41); fi = np.nonzero(f)[0]; W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 4000); out = dict(cell=c, N=N, F=F, budget=b.tolist())
for n, k in (('gap', rk(LG, wb)), ('weight', rk(-wb, wb)), ('restricted', rk(-zw, zw))):
    A = np.array([k[fi] < round(x / 100 * N) for x in b]).T; lo, hi = np.quantile(W @ A.astype(int) / F * 100, [.025, .975], 0); out[n] = dict(y=(A.mean(0) * 100).tolist(), lo=lo.tolist(), hi=hi.tolist())
e = [-np.inf, -1e-9, 1e-9, 5, 10, 15, 20, 30, np.inf]; out['bins'] = [[int(f[(LG > x) & (LG <= y)].sum()), int(((LG > x) & (LG <= y)).sum())] for x, y in zip(e[:-1], e[1:])]
json.dump(out, open(f'paper/figs/data/{c}.json', 'w')); print(c, N, F, out['bins'], 'gap at 1%', round(out['gap']['y'][20], 1), 'restricted', round(out['restricted']['y'][20], 1))
