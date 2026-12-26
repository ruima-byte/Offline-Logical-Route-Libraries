"""Pre-registered test of recipe v2 (实验记录 §7e) on fresh seed 6000+: library-gap-alone post-selection.
Per cell: catch (share of failures among the top x% most suspicious) at x = 1, 2, 5, 10% for
  v2 library, frozen v1 library (§6s), solution weight; paired Poisson bootstrap (B=2000) for v2 − v1 and v2 − weight.
Ranking rule as frozen in §6x: LG ascending, ties -> larger solution weight first. -> logs/v2/eval.txt"""
import os, pickle, numpy as np, stim
from dem import dem_matrices
import lgq
CELLS = [('BB72 ×1 Relay-BP', ['72_x1_relay'], 'lib72_relay_learned.pkl', 'libs/lib72_v2.pkl'),
         ('BB72 ×1.5 Relay-BP', ['72_x1.5_relay'], 'lib72_relay_learned.pkl', 'libs/lib72_v2.pkl'),
         ('BB72 ×1 BP-LSD', ['72_x1_lsd'], 'lib72_r6_x2_learned.pkl', 'libs/lib72_v2.pkl'),
         ('BB108 ×1 BP-LSD', ['108_x1_lsd'], 'lib108_r10_x2_learned.pkl', 'libs/lib108_v2.pkl'),
         ('BB144 ×1 BP-LSD', ['144_x1_lsd_a', '144_x1_lsd_b'], 'lib144_x2_learned_len14.pkl', 'libs/lib144_v2.pkl')]
XS = (.01, .02, .05, .10)
out = open('logs/v2/eval.txt', 'w')
def p(*s): print(*s, flush=True); print(*s, file=out, flush=True)
rng = np.random.default_rng(6000)
for name, parts, v1, v2 in CELLS:
    if not all(os.path.exists(f'logs/v2/{c}.pkl') for c in parts): p(f'{name}: missing data'); continue
    Cs = [pickle.load(open(f'logs/v2/{c}.pkl', 'rb')) for c in parts]; R = sum((C['res'] for C in Cs), [])
    assert len({C['args']['circuit'] for C in Cs}) == 1 and all(C['args']['seed0'] >= 6000 for C in Cs)
    H, L, q = dem_matrices(stim.Circuit.from_file(Cs[0]['args']['circuit'])); w = np.log((1 - q) / q); N = len(R)
    fail = np.array([r['lam'] != r['true'] for r in R]); wb = np.array([r['wb'] for r in R]); sups = [np.asarray(r['sup'], np.int32) for r in R]
    def rk_of(score):
        o = np.lexsort((-wb, score)); rk = np.empty(N, int); rk[o] = np.arange(N); return rk
    ranks, info = {}, {}
    for tag, lib in (('v2', v2), ('v1', v1)):
        Z = pickle.load(open(lib, 'rb'))['lib']; I = lgq.build(Z, w, H.shape[1]); LG, _, tns = lgq.batch(I, sups, reps=3)
        ranks[tag] = rk_of(LG); info[tag] = f'{len(Z)} routes, query mean {tns.mean() / 1e3:.2f} us p99 {np.quantile(tns, .99) / 1e3:.2f} us (loaded machine)'
    ranks['weight'] = rk_of(-wb)
    F = fail.sum(); W = rng.poisson(1, (2000, N)); Wf = W @ fail.astype(int)
    p(f'\n=== {name}: N={N}, fails={F} ({F / N * 100:.3f}%), seeds {[C["args"]["seed0"] for C in Cs]}')
    for tag in ('v2', 'v1'): p(f'  {tag}: {info[tag]}')
    for x in XS:
        c = {t: (rk < round(x * N)) & fail for t, rk in ranks.items()}; s = f'  丢 {x:.0%}: v2 抓 {c["v2"].sum() / F * 100:5.1f}% | v1 {c["v1"].sum() / F * 100:5.1f}% | 权重 {c["weight"].sum() / F * 100:5.1f}%'
        for ref in ('v1', 'weight'):
            dd = c['v2'].astype(int) - c[ref].astype(int); b = W @ dd / Wf * 100; lo, hi = np.quantile(b, [.025, .975])
            v = '▲' if lo > 0 else ('✗' if hi < 0 else '≈'); s += f' | v2−{ref} {dd.sum() / F * 100:+5.1f} [{lo:+.1f},{hi:+.1f}] {v}'
        p(s)
