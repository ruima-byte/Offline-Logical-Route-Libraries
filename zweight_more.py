"""The Z-restricted weight (see zweight.py) on the other SI1000 tables. usage: zweight_more.py window DEC | confirm | escalate CELL PROCS | gate CELL | timing"""
import sys, pickle, time, numpy as np, stim, lgq
from overlap_eval import rk
from dem import dem_matrices
def rel(circ, H, L): C = stim.Circuit.from_file(circ) if isinstance(circ, str) else circ; co = C.get_detector_coordinates(); return H[np.array([co[i][3] for i in range(C.num_detectors)]) >= 3].any(0) | L.any(0)
t = sys.argv[1]; o = open('logs/review/zmore_' + '_'.join(sys.argv[1:3]) + '.txt', 'w')
def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
def table(S, f, B, ref='LG'):
    F = int(f.sum()); fi = np.nonzero(f)[0]; W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 4000); A = {n: np.array([k[fi] < b for b in B]).T for n, k in S.items()}
    for n, a in A.items(): lo, hi = np.quantile(W @ (A[ref].astype(int) - a.astype(int)) / F * 100, [.025, .975], 0); p(f'  {n:9s}' + ' '.join(f'{v:6.1%}' for v in a.mean(0)) + f'   {ref} minus this ' + ' '.join(f'[{x:+.0f},{y:+.0f}]' for x, y in zip(lo, hi)))
if t == 'window':
    from window import long_circuit, model
    d = pickle.load(open(f'logs/window/{sys.argv[2]}.pkl', 'rb')); c = long_circuit(d['R']); K, q, X = model(c); w = np.log((1 - q) / q); co = c.get_detector_coordinates()
    r = np.array([any(co[i][3] >= 3 for i in k[0]) or len(k[1]) > 0 for k in K]); R = [x for x in d['res'] if x[1]]; f = np.array([x[2] for x in R]); wb = np.array([w[x[0]].sum() for x in R]); zw = np.array([w[x[0]][r[x[0]]].sum() for x in R])
    LG = lgq.batch(lgq.build([tuple(z) for z in pickle.load(open(f'logs/window/lib24_{sys.argv[2]}.pkl', 'rb'))['lib']], w, len(K)), [x[0] for x in R], reps=1)[0]; N, F = len(f), f.sum(); p('window', sys.argv[2], N, F, f'relevant faults {r.mean():.0%}; 1x 2x 5x 1% 5%'); table({'LG': rk(LG, wb), 'weight': rk(-wb, wb), 'Z-weight': rk(-zw, zw)}, f, [F, 2 * F, 5 * F, round(.01 * N), round(.05 * N)])
elif t == 'confirm':
    d = pickle.load(open('logs/confirm/S_shots.pkl', 'rb')); D = pickle.load(open('logs/confirm/S_shots_dec.pkl', 'rb')); H, L, q = dem_matrices(stim.Circuit.from_file(d['circuit'])); w = np.log((1 - q) / q); r = rel(d['circuit'], H, L); v = w * r; e = np.cumsum(d['len']); c0 = np.concatenate([[0], np.cumsum(v[d['flat']])]); zw = (c0[e] - c0[e - d['len']])[d['ok']]; f = D['fail']; assert (f == d['fail'][d['ok']]).all(); N, F = len(f), f.sum()
    p('confirm SI1000', N, F, '1x 2x 5x 1% 5%'); table({**D['r'], 'Z-weight': rk(-zw, zw)}, f, [F, 2 * F, 5 * F, round(.01 * N), round(.05 * N)])
    k = rk(-zw, zw); s = np.zeros(N, bool); s[D['sel']] = True; a = np.zeros(N, bool); a[D['sel']] = D['after']
    for n, B in (('2x', 2 * F), ('1%', round(.01 * N))): m = k < B; p(f'  re-decode Z-weight {n}: not re-decoded before {(m & ~s).sum()}; net fixed {(m & s & f).sum() - (m & s & a).sum()} (others can only be broken)')
elif t == 'escalate':
    from multiprocessing import Pool; import escalate_relay as E
    c = sys.argv[2]; D = pickle.load(open(f'logs/escalate_relay/{c}.pkl', 'rb')); C = pickle.load(open(f'logs/final/{c}.pkl', 'rb')); A, R = C['args'], C['res']; N = len(R); H, L, q = dem_matrices(stim.Circuit.from_file(A['circuit'])); w = np.log((1 - q) / q); r = rel(A['circuit'], H, L)
    zw = np.array([w[x['sup']][r[x['sup']]].sum() for x in R]); k = rk(-zw, zw); f, af = D['fail'], D['after'].copy(); s = np.zeros(N, bool); s[D['sel']] = True; miss = np.nonzero((k < round(.05 * N)) & ~s)[0]; t0 = time.time()
    with Pool(int(sys.argv[3]), initializer=E.init, initargs=(A['circuit'],)) as P: X = P.map(E.work, E.shots(A, R, N, miss), chunksize=4)
    for i, (lam, good, _) in zip(miss, X): af[i] = lam != tuple(R[i]['true']) if good else f[i]
    pickle.dump(dict(miss=miss, X=X, rank=k), open(f'logs/escalate_relay/zweight_{c}.pkl', 'wb')); W = np.random.default_rng(1).poisson(1, (2000, N)).astype(np.int16); g = f.astype(int) - af.astype(int); p(c, 'fails', f.sum(), 'extra re-decoded', len(miss), f'{time.time()-t0:.0f}s; left at 1/2/5%')
    for n, u in (('LG', D['rk']['LG']), ('weight', D['rk']['weight']), ('Z-weight', k)):
        p(f'  {n:9s}', ' / '.join(str(int(f.sum() - g[u < round(b * N)].sum())) for b in (.01, .02, .05)), ' LG removes more by', *['[%+.0f,%+.0f]' % tuple(np.quantile(W @ ((D['rk']['LG'] < round(b * N)).astype(int) * g - (u < round(b * N)).astype(int) * g), [.025, .975])) for b in (.01, .02, .05)])
elif t == 'timing':
    import confirm72 as Q, relay_bp, scipy.sparse as sp
    d = pickle.load(open('logs/confirm/S_shots.pkl', 'rb')); D = pickle.load(open('logs/confirm/S_shots_dec.pkl', 'rb')); H, L, q = dem_matrices(stim.Circuit.from_file(d['circuit'])); F = int(D['fail'].sum()); gi = np.nonzero(d['ok'])[0]; rng = np.random.default_rng(5); mk = lambda nc: relay_bp.RelayDecoderF32(sp.csr_matrix(H, dtype=np.uint8), error_priors=np.asarray(q, np.float64), gamma0=0.1, pre_iter=80, num_sets=300, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=nc)
    a, b = mk(5), mk(50); C = stim.Circuit.from_file(d['circuit']); m = {}
    e = np.cumsum(d['len']); T = {'LG 2x': np.nonzero(D['r']['LG'] < 2 * F)[0], 'LG 1%': np.nonzero(D['r']['LG'] < .01 * len(D['fail']))[0], 'all': np.arange(len(gi))}
    for n, I in T.items():
        x = []
        for i in rng.choice(I, 80, replace=False):
            j = gi[i]; h = np.zeros(H.shape[1], int); h[d['flat'][e[j] - d['len'][j]:e[j]]] = 1; s = ((H @ h) % 2).astype(np.uint8); y = []
            for z in (a, b): u = time.perf_counter(); z.decode_detailed(s); y.append(time.perf_counter() - u)
            x.append(y)
        m[n] = np.mean(x, 0) * 1e3; p(f'{n:6s} stop5 mean {m[n][0]:.0f} ms, stop50 mean {m[n][1]:.0f} ms, max {np.max(x)*1e3:.0f}')
    p(f"mean overhead of re-decoding: 2x budget {2*F/len(gi)*m['LG 2x'][1]/m['all'][0]:.1%}, 1% budget {.01*m['LG 1%'][1]/m['all'][0]:.1%}")
