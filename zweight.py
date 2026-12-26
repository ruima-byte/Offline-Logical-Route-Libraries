"""Is solution weight a weak baseline on the SI1000 circuits because it counts X-type faults that cannot cause a Z-memory failure?  Z-weight = weight of the output faults that
touch a memory-basis (type 3-5) detector or flip an observable.  usage: zweight.py CELL -> logs/review/zweight_CELL.txt"""
import sys, pickle, numpy as np, stim
from lib_study import cell, lg, OWN; from overlap_eval import rk
from dem import dem_matrices
c = sys.argv[1]; D = cell(c); circ = pickle.load(open(f'logs/final/{c}.pkl', 'rb'))['args']['circuit']; C = stim.Circuit.from_file(circ); co = C.get_detector_coordinates(); T = np.array([co[i][3] for i in range(C.num_detectors)]); H, L, w = D['H'], D['L'], D['w']; z = T >= 3
rel = H[z].any(0) | L.any(0); f, wb, sup = D['fail'], D['wb'], D['sups']; N, F = len(f), f.sum(); zw = np.array([w[s][rel[s]].sum() for s in sup]); LG = lg(D, pickle.load(open(OWN[c] + '.pkl', 'rb'))['lib'])[0]
S = {'LG (ties: weight)': rk(LG, wb), 'LG (ties: Z-weight)': rk(LG, zw), 'weight': rk(-wb, wb), 'Z-weight': rk(-zw, zw)}
if 'dH' in D['R'][0]: d = -np.array([x['dH'] for x in D['R']], float); S['dH'] = rk(d, wb)
if 'iters' in D['R'][0]: S['iterations'] = rk(-np.array([x['iters'] for x in D['R']], float), wb)
o = open(f'logs/review/zweight_{c}.txt', 'w'); B = [F, 2 * F, 5 * F, round(.01 * N), round(.02 * N), round(.05 * N)]; fi = np.nonzero(f)[0]; W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 4000); A = {n: np.array([k[fi] < b for b in B]).T for n, k in S.items()}
def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
Zl = pickle.load(open(OWN[c] + '.pkl', 'rb'))['lib']; p(f'== {c}: {F} fails / {N}; faults relevant to the Z memory {rel.mean():.0%}; share of output weight that is irrelevant {1 - zw.sum() / wb.sum():.0%}; library faults irrelevant {np.mean([not rel[j] for q in Zl[:3000] for j in q]):.1%}; budgets 1x 2x 5x 1% 2% 5%')
for n, a in A.items(): lo, hi = np.quantile(W @ (A['LG (ties: weight)'].astype(int) - a.astype(int)) / F * 100, [.025, .975], 0); p(f'  {n:20s}' + ' '.join(f'{v:6.1%}' for v in a.mean(0)) + '   LG minus this ' + ' '.join(f'[{x:+.0f},{y:+.0f}]' for x, y in zip(lo, hi)))
