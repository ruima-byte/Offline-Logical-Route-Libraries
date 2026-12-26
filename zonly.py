"""SI1000 circuits with the X-type detectors removed (they are irrelevant to a Z memory): circuit copy, projected library, evaluation.
usage: zonly.py setup SRC LIB TAG | eval TAG SHOTS.pkl"""
import sys, pickle, numpy as np, stim
from dem import dem_matrices
if sys.argv[1] == 'setup':
    src, lib, tag = sys.argv[2:5]; c = stim.Circuit.from_file(src).flattened(); co = stim.Circuit.from_file(src).get_detector_coordinates(); o = stim.Circuit(); k = 0; new = {}
    for i in c:
        if i.name == 'SHIFT_COORDS': continue
        if i.name == 'DETECTOR':
            if co[k][3] >= 3: new[k] = len(new); o.append('DETECTOR', i.targets_copy(), co[k])
            k += 1
        else: o.append(i)
    assert k == len(co); o.to_file(f'circuits/zonly_{tag}.stim'); _, _, _, K = dem_matrices(stim.Circuit.from_file(src), return_keys=True); H, L, q, K2 = dem_matrices(o, return_keys=True); kid = {(tuple(sorted(a)), tuple(sorted(b))): j for j, (a, b) in enumerate(K2)}; out = set()
    pr = [kid.get((tuple(sorted(new[d] for d in a if d in new)), tuple(sorted(b)))) if (any(d in new for d in a) or b) else -1 for a, b in K]; assert None not in pr
    Z = pickle.load(open(lib, 'rb'))['lib']
    for z in Z:
        s = set()
        for j in z: s ^= {pr[j]} - {-1}
        s = tuple(sorted(s)); assert not (H[:, s].sum(1) % 2).any() and (L[:, s].astype(int).sum(1) % 2).any(); out.add(s)
    pickle.dump(dict(lib=sorted(out)), open(f'logs/zonly/lib_{tag}.pkl', 'wb')); print(tag, 'detectors', len(co), '->', len(new), 'faults', len(K), '->', len(K2), 'routes', len(Z), '->', len(out))
else:
    import lgq; from overlap_eval import rk
    tag, fn = sys.argv[2:4]; d = pickle.load(open(fn, 'rb')); H, L, q = dem_matrices(stim.Circuit.from_file(d['circuit'])); w = np.log((1 - q) / q); ok = d['ok']; e = np.cumsum(d['len']); c0 = np.concatenate([[0], np.cumsum(w[d['flat']])]); wb = (c0[e] - c0[e - d['len']])[ok]; f = d['fail'][ok]; N, F = len(f), f.sum()
    sup = [d['flat'][b - n:b].astype(np.int32) for b, n, k in zip(e, d['len'], ok) if k]; Z = [tuple(z) for z in pickle.load(open(f'logs/zonly/lib_{tag}.pkl', 'rb'))['lib']]; LG, _, t = lgq.batch(lgq.build(Z, w, H.shape[1]), sup, reps=1); S = {'LG': rk(LG, wb), 'weight': rk(-wb, wb)}
    if d['iters'].any(): S['iterations'] = rk(-d['iters'][ok].astype(float), wb); S['union'] = rk(np.minimum(S['LG'], S['iterations']).astype(float), wb)
    B = [F, 2 * F, 5 * F, round(.01 * N), round(.05 * N)]; fi = np.nonzero(f)[0]; W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 4000); A = {n: np.array([k[fi] < b for b in B]).T for n, k in S.items()}; o = open(f'logs/zonly/eval_{tag}.txt', 'w')
    def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
    p(f'== Z-only {tag}: {len(ok)} shots, not converged {(~ok).sum()}; {F} fails ({F/N:.3%}); {len(Z)} routes, {t.mean()/1e3:.2f} us; budgets 1x 2x 5x 1% 5%')
    for n, a in A.items(): lo, hi = np.quantile(W @ (A['LG'].astype(int) - a.astype(int)) / F * 100, [.025, .975], 0); p(f'  {n:11s}' + ' '.join(f'{v:6.1%}' for v in a.mean(0)) + '   LG minus this ' + ' '.join(f'[{x:+.0f},{y:+.0f}]' for x, y in zip(lo, hi)))
