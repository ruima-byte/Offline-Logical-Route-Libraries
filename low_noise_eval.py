"""BB144 low-noise test (log 7o). usage: low_noise_eval.py FILE.pkl ... -> logs/uniform/lownoise_{tag}.txt"""
import sys, os, pickle, numpy as np, stim, lgq
from dem import dem_matrices
U = 'logs/uniform/'; S = {n: set(map(tuple, pickle.load(open(U + f, 'rb'))['lib'])) for n, f in (('small learned', 'lib144.pkl'), ('big learned', 'lib144_big.pkl'), ('enumerated', 'lib144_enumT1K12.pkl'))}; S['MAIN enum+learned'] = S['big learned'] | S['enumerated']
for fn in sys.argv[1:]:
    d = pickle.load(open(fn, 'rb')); H, L, q = dem_matrices(stim.Circuit.from_file(d['circuit'])); w = np.log((1 - q) / q); ok = d['ok']; c0 = np.concatenate([[0], np.cumsum(w[d['flat']])]); e = np.cumsum(d['len']); wb = (c0[e] - c0[e - d['len']])[ok]; f = d['fail'][ok]; it = d['iters'][ok].astype(float); N, F = len(f), f.sum(); fi = np.nonzero(f)[0]
    sup = [d['flat'][b - n:b].astype(np.int32) for b, n, k in zip(e, d['len'], ok) if k]; o = open(U + 'lownoise_' + os.path.basename(fn)[:-4] + '.txt', 'w'); W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 4000); C = {}; B = [F, 2 * F, 5 * F, round(.01 * N)]
    def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
    p(f"== {d['circuit']}: {len(ok)} shots, not converged {(~ok).sum()} (fail {d['fail'][~ok].sum()}); converged {N}, fails {F} ({F/N:.4%}); budgets 1x 2x 5x of failures, 1% of shots")
    def add(n, k, note=''): r = np.empty(N, int); r[np.lexsort((-wb, k))] = np.arange(N); C[n] = np.array([r[fi] < b for b in B]).T; p(f'  {n:20s}' + '  '.join(f'{v:6.1%}' for v in C[n].mean(0)) + note)
    add('weight', -wb); add('iterations', -it)
    for n, Z in S.items(): LG, _, t = lgq.batch(lgq.build(sorted(Z), w, H.shape[1]), sup, reps=1); add(n, LG, f'   ({len(Z)} routes, {t.mean()/1e3:.0f} us)')
    for n in ('weight', 'iterations'): lo, hi = np.quantile(W @ (C['MAIN enum+learned'].astype(int) - C[n].astype(int)) / F * 100, [.025, .975], 0); p(f'  MAIN minus {n}: ' + '  '.join(f'[{a:+.0f},{b:+.0f}]' for a, b in zip(lo, hi)))
