"""Library-centred analyses on the frozen final-evaluation data (logs/final/*.pkl); LG queries only, no new decoding.
 sat  : saturation — random subsets of k base routes (+ translation closure) -> LG-alone catch at 1% / 5% abort (5% = gate recall)
 pers : decoder personality — every BB72 library on every BB72 cell, paired Poisson bootstrap vs the cell's own library
 fix  : library correction — when LG < tau, replace e_hat by e_hat + z* (same syndrome, lighter by -LG); count fixed / broken
usage: python3 lib_study.py {sat|pers|fix} CELL [CELL ...]  -> logs/lib_study/{task}_{cell}.txt"""
import sys, os, pickle, time, numpy as np, stim, scipy.sparse as sp
from dem import dem_matrices
from translations import build_maps, closure
import lgq
OWN = {'72_x1_lsd': 'lib72_r6_x2_learned', '72_x1_relay': 'lib72_relay_learned', '72_x1.5_relay': 'lib72_relay_learned',
       '108_x1_lsd': 'lib108_r10_x2_learned', '144_x1_lsd': 'lib144_x2_learned_len14'}
BASE = {'lib144_x2_learned_len14': ('lib144_x2_partial', 14)}   # len14 lib = partial base routes with len <= 14 (+ witness)
LIBS72 = ['lib72_complete', 'lib72_r6_x2_learned', 'lib72_relay_learned']
NAME = {'lib72_complete': '完整枚举(长度6)', 'lib72_r6_x2_learned': 'BP-LSD学的', 'lib72_relay_learned': 'Relay学的', 'union': '三者合并'}
def cell(c):
    C = pickle.load(open(f'logs/final/{c}.pkl', 'rb')); R = C['res']
    H, L, q = dem_matrices(stim.Circuit.from_file(C['args']['circuit'])); w = np.log((1 - q) / q)
    return dict(R=R, N=len(R), H=H, L=L, w=w, sups=[np.asarray(r['sup'], np.int32) for r in R], fail=np.array([r['lam'] != r['true'] for r in R]),
                wb=np.array([r['wb'] for r in R]), lam=np.array([r['lam'] for r in R], np.uint8), true=np.array([r['true'] for r in R], np.uint8))
def lg(D, Z):
    I = lgq.build(Z, D['w'], D['H'].shape[1]); return lgq.batch(I, D['sups'], reps=1)
def rank(D, LG):
    o = np.lexsort((-D['wb'], LG)); rk = np.empty(D['N'], int); rk[o] = np.arange(D['N']); return rk
def caught(D, rk, x): return (rk < round(x * D['N'])) & D['fail']
def sat(c, out):
    D = cell(c); lib = OWN[c]; src, lmax = BASE.get(lib, (lib, 10 ** 9)); Lb = pickle.load(open(src + '.pkl', 'rb'))
    base = [z for z in Lb['base'] if len(z) <= lmax]; circ = stim.Circuit.from_file(Lb['circuit'])
    H, L, q, keys = dem_matrices(circ, return_keys=True); Hs, Ls = sp.csc_matrix(H), sp.csc_matrix(L)
    und = lambda cols: not (np.asarray(Hs[:, list(cols)].sum(1)).ravel() % 2).any() and (np.asarray(Ls[:, list(cols)].sum(1)).ravel() % 2).any()
    maps, tmaps = build_maps(circ, H, L, q, keys); F = D['fail'].sum(); rng = np.random.default_rng(0)
    print(f'# {c}: N={D["N"]} fails={F}; library {lib}: {len(base)} base routes (lengths {min(map(len, base))}-{max(map(len, base))})', file=out, flush=True)
    print('# k  rep  routes_after_closure  catch@1%  catch@5%', file=out, flush=True)
    for k in [1, 2, 3, 5, 10, 20, 40, 80, len(base)]:
        if k > len(base): continue
        for rep in range(1 if k == len(base) else 8):
            sub = [base[i] for i in rng.choice(len(base), k, replace=False)]; Z = sorted(closure(sub, maps, tmaps, und))
            rk = rank(D, lg(D, Z)[0])
            print(f'{k:4d} {rep:3d} {len(Z):7d} {caught(D, rk, .01).sum() / F * 100:6.1f} {caught(D, rk, .05).sum() / F * 100:6.1f}', file=out, flush=True)
def pers(c, out, B=1000):
    D = cell(c); F = D['fail'].sum(); Zs = {n: pickle.load(open(n + '.pkl', 'rb'))['lib'] for n in LIBS72}
    Zs['union'] = sorted(set().union(*map(set, Zs.values())))
    C = {n: {x: caught(D, rank(D, lg(D, Z)[0]), x) for x in (.01, .02, .05)} for n, Z in Zs.items()}
    own = OWN[c]; rng = np.random.default_rng(1); W = rng.poisson(1, (B, D['N']))
    print(f'# {c}: N={D["N"]} fails={F}; own library = {NAME[own]}; catch = share of failures in the top x% by LG', file=out)
    for n in Zs:
        s = f'{NAME[n]:14s} {len(Zs[n]):6d} 条 |'
        for x in (.01, .02, .05):
            d = C[n][x].astype(int) - C[own][x].astype(int); bs = W @ d / (W @ D['fail'].astype(int)) * 100
            lo, hi = np.quantile(bs, [.025, .975]); s += f' 丢{x:.0%}: 抓 {C[n][x].sum() / F * 100:5.1f}% (vs 自己的库 {d.sum() / F * 100:+5.1f} [{lo:+.1f},{hi:+.1f}])'
        print(s, file=out, flush=True)
def fix(c, out):
    D = cell(c); Z = pickle.load(open(OWN[c] + '.pkl', 'rb'))['lib']; LG, arg, _ = lg(D, Z); F = D['fail'].sum(); Ls = sp.csc_matrix(D['L'])
    flip = np.array([np.asarray(Ls[:, list(Z[a])].sum(1)).ravel() % 2 for a in arg], np.uint8); new = D['lam'] ^ flip
    ok_new = (new == D['true']).all(1); print(f'# {c}: N={D["N"]} base fails={F} ({F / D["N"] * 100:.3f}%)', file=out)
    print('# tau  patched  fixed  broken  fails_after  rate_after', file=out)
    for tau in [-10, -5, -2, 0, 2, 5]:
        m = LG < tau; fx = (m & D['fail'] & ok_new).sum(); br = (m & ~D['fail'] & ~ok_new).sum(); fa = F - fx + br
        print(f'{tau:5d} {m.sum():7d} {fx:6d} {br:7d} {fa:8d} {fa / D["N"] * 100:9.4f}%', file=out, flush=True)
    m = (LG < 0) & D['fail']; print(f'# failures with LG<0 whose patch lands in the wrong class (multi-obs): {(m & ~ok_new).sum()}', file=out)
if __name__ == '__main__':
    task = sys.argv[1]; os.makedirs('logs/lib_study', exist_ok=True)
    for c in sys.argv[2:]:
        t = time.time()
        with open(f'logs/lib_study/{task}_{c}.txt', 'w') as out: globals()[task](c, out); print(f'# {time.time() - t:.0f}s', file=out)
        print(open(f'logs/lib_study/{task}_{c}.txt').read(), flush=True)
