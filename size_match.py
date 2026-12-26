"""Is a Relay-BP-learned library worse for BP-LSD because of its routes or its size?  BB72, SI1000, final-evaluation shots; BP-LSD library cut to the same number of
base routes (12 random draws), and the reverse for Relay-BP shots -> logs/review/size_match.txt"""
import sys, pickle, numpy as np, stim, scipy.sparse as sp, lgq
from dem import dem_matrices; from translations import build_maps, closure; from lib_study import cell; from overlap_eval import rk
c = stim.Circuit.from_file('circuits/bb72_r6_Z_x1.stim'); H, L, q, keys = dem_matrices(c, return_keys=True); maps, tm = build_maps(c, H, L, q, keys); Hs, Ls = sp.csc_matrix(H), sp.csc_matrix(L)
def und(z): z = list(z); return not (np.asarray(Hs[:, z].sum(1)).ravel() % 2).any() and (np.asarray(Ls[:, z].sum(1)).ravel() % 2).any()
A, R = (pickle.load(open(f, 'rb')) for f in ('lib72_r6_x2_learned.pkl', 'lib72_relay_learned.pkl')); Ab, Rb = ([tuple(z) for z in d['base']] for d in (A, R)); o = open('logs/review/size_match.txt', 'w'); rng = np.random.default_rng(3)
def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
orb = {z: closure([z], maps, tm, und) for z in set(Ab) | set(Rb)}; p('base routes', len(Ab), len(Rb), 'median length', np.median([len(z) for z in Ab]), np.median([len(z) for z in Rb]))
draws = [set().union(*(orb[Ab[i]] for i in rng.choice(len(Ab), len(Rb), replace=False))) for _ in range(12)]
for cl in ('72_x1_lsd', '72_x1_relay'):
    D = cell(cl); f, wb = D['fail'], D['wb']; F, N = f.sum(), len(f); B = (2 * F, .01 * N, .02 * N, .05 * N); g = lambda Z: (lambda r: np.array([(r[f] < b).mean() for b in B]))(rk(lgq.batch(lgq.build(sorted(Z), D['w'], D['H'].shape[1]), D['sups'], reps=1)[0], wb)); fmt = lambda v: ' '.join(f'{x:6.1%}' for x in v)
    X = np.array([g(Z) for Z in draws]); p(f'== shots of {cl} ({F} fails); budgets 2x 1% 2% 5%'); p('  BP-LSD library, full        ', fmt(g(A['lib'])), len(A['lib']), 'routes'); p('  BP-LSD library, same #base  ', fmt(np.median(X, 0)), 'range', fmt(X.min(0)), '..', fmt(X.max(0)), f'{np.median([len(Z) for Z in draws]):.0f} routes'); p('  Relay-BP library            ', fmt(g(R['lib'])), len(R['lib']), 'routes'); p('  both                        ', fmt(g(set(map(tuple, A['lib'])) | set(map(tuple, R['lib'])))))
