"""Relay-BP under uniform circuit noise (log 7l). run CIRCUIT SHOTS SEED0 PROCS OUT ; eval LIB OUT... -> logs/uniform/eval_{tag}.txt"""
import sys, os, time, pickle, numpy as np, stim, scipy.sparse as sp
from multiprocessing import Pool
from dem import dem_matrices
G = {}
def init(path):
    import relay_bp; c = stim.Circuit.from_file(path); H, L, q = dem_matrices(c); G.update(c=c, H=sp.csr_matrix(H, dtype=np.int32), L=sp.csr_matrix(L, dtype=np.int32))
    G['d'] = relay_bp.RelayDecoderF32(sp.csr_matrix(H, dtype=np.uint8), error_priors=np.asarray(q, np.float64), gamma0=0.1, pre_iter=80, num_sets=300, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=5)
    if os.environ.get('DEC') == 'lsd':   # same BP-LSD settings as harvest.py; iterations stored as 0
        from ldpc import BpLsdDecoder; from types import SimpleNamespace as NS
        B = BpLsdDecoder(sp.csr_matrix(H), error_channel=list(q), max_iter=30, bp_method='minimum_sum', ms_scaling_factor=0.625, schedule='parallel', lsd_method='lsd_cs', lsd_order=0)
        G['d'] = NS(decode_detailed=lambda s: NS(decoding=B.decode(s), iterations=0))
def work(a):
    seed, n = a; D, O = G['c'].compile_detector_sampler(seed=seed).sample(n, separate_observables=True); sup, ok, f, it = [], np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, np.int32)
    for i in range(n):
        r = G['d'].decode_detailed(D[i].astype(np.uint8)); it[i] = r.iterations; e = np.asarray(r.decoding, np.int32); sup.append(np.nonzero(e)[0].astype(np.int16)); ok[i] = ((G['H'] @ e) % 2 == D[i]).all(); f[i] = ((G['L'] @ e) % 2 != O[i]).any()
    return np.concatenate(sup), np.array([len(s) for s in sup], np.int32), ok, f, it
if sys.argv[1] == 'run':
    circ, n, s0, pr, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]; t = time.time(); ch = 500
    with Pool(pr, initializer=init, initargs=(circ,)) as p: R = p.map(work, [(s0 + i, ch) for i in range(n // ch)], chunksize=1)
    d = dict(circuit=circ, seed0=s0, flat=np.concatenate([r[0] for r in R]), len=np.concatenate([r[1] for r in R]), ok=np.concatenate([r[2] for r in R]), fail=np.concatenate([r[3] for r in R]), iters=np.concatenate([r[4] for r in R])); pickle.dump(d, open(out, 'wb'))
    print(circ, len(d['ok']), 'shots', d['fail'].sum(), 'fails, not converged', (~d['ok']).sum(), f'{time.time()-t:.0f}s')
else:
    import lgq; Z = [tuple(z) for z in pickle.load(open(sys.argv[2], 'rb'))['lib']]; X = (.001, .002, .005, .01, .02, .05)
    for fn in sys.argv[3:]:
        d = pickle.load(open(fn, 'rb')); H, L, q = dem_matrices(stim.Circuit.from_file(d['circuit'])); w = np.log((1 - q) / q); ok, f = d['ok'], d['fail']; c0 = np.concatenate([[0], np.cumsum(w[d['flat']])]); e = np.cumsum(d['len']); wb = c0[e] - c0[e - d['len']]
        sup = [d['flat'][b - l:b].astype(np.int32) for b, l, k in zip(e, d['len'], ok) if k]; LG, _, t = lgq.batch(lgq.build(Z, w, H.shape[1]), sup, reps=1); wb, F = wb[ok], f[ok]; N, nf = len(F), F.sum(); fi = np.nonzero(F)[0]; W = np.random.default_rng(1).multinomial(nf, [1 / nf] * nf, 4000); C = {}
        out = open('logs/uniform/eval_' + os.path.basename(fn)[:-4] + '.txt', 'w')
        def p(*x): print(*x, flush=True); print(*x, file=out, flush=True)
        p(f"== {d['circuit']}: {len(ok)} shots; not converged {(~ok).sum()} (fail {f[~ok].sum()}); converged {N}, fails {nf} ({nf/N:.4%}); library {len(Z)} routes, query {t.mean()/1e3:.2f} us")
        for n, k in (('LG', LG), ('weight', -wb)): r = np.empty(N, int); r[np.lexsort((-wb, k))] = np.arange(N); C[n] = np.array([r[fi] < round(x * N) for x in X]).T
        b = np.quantile(W @ (C['LG'].astype(int) - C['weight'].astype(int)) / nf * 100, [.025, .975], 0)
        for j, x in enumerate(X): p(f'  abort {x:.1%}: LG {C["LG"][:, j].mean():.1%}  weight {C["weight"][:, j].mean():.1%}  diff [{b[0][j]:+.1f},{b[1][j]:+.1f}]')
        z = abs(LG) < 1e-9; p(f'  LG<0: {(LG < -1e-9).sum()} shots {F[LG < -1e-9].sum()} fails;  LG=0: {z.sum()} shots {F[z].sum()} fails')
