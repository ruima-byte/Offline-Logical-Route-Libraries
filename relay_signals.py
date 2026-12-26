"""Signals Relay-BP itself could give for free: iteration count, and whether successive converged solutions agree. The API returns only the lightest of the converged
solutions, so we rerun with stop_nconv = 1..5 (same seed, hence same relay sequence): result k = lightest of the first k. A heavier solution in another class stays
invisible, so 'class changed' is a lower bound on disagreement.   run CELL PROCS NSUCC -> logs/uniform/sig_CELL.pkl ; eval CELL.. -> logs/uniform/signals.txt
CELL: u72_p002 u72_p001 u144_p004 (logs/uniform) or 72_x1_relay (logs/final)"""
import sys, pickle, time, numpy as np, stim, scipy.sparse as sp
from multiprocessing import Pool
from dem import dem_matrices
G = {}
def source(c):
    if c[0] == 'u': d = pickle.load(open(f'logs/uniform/{c[1:]}.pkl', 'rb')); return d['circuit'], d['seed0'], 500, d['fail'], d['ok']
    C = pickle.load(open(f'logs/final/{c}.pkl', 'rb')); A = C['args']; return A['circuit'], A['seed0'], A['chunk'], np.array([r['lam'] != r['true'] for r in C['res']]), np.ones(len(C['res']), bool)
def init(path):
    import relay_bp; c = stim.Circuit.from_file(path); H, L, q = dem_matrices(c); G.update(c=c, H=sp.csr_matrix(H, dtype=np.int32), L=sp.csr_matrix(L, dtype=np.int32), w=np.log((1 - q) / q))
    G['d'] = [relay_bp.RelayDecoderF32(sp.csr_matrix(H, dtype=np.uint8), error_priors=np.asarray(q, np.float64), gamma0=0.1, pre_iter=80, num_sets=300, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=k) for k in range(1, 6)]
def work(a):
    s, o = a; it, wt, cl = [], [], []
    for d in G['d']: r = d.decode_detailed(s); e = np.asarray(r.decoding, np.int32); it.append(r.iterations); wt.append(float(G['w'][e == 1].sum())); cl.append(tuple(((G['L'] @ e) % 2).tolist()))
    return it, wt, [cl[k] != cl[4] for k in range(5)], sum(cl[k] != cl[k + 1] for k in range(4)), cl[4] != tuple(o.astype(int).tolist())
if sys.argv[1] == 'run':
    c, pr, ns = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); circ, s0, ch, f, ok = source(c); t = time.time(); S = np.nonzero(~f & ok)[0]; sel = np.sort(np.concatenate([np.nonzero(f & ok)[0], np.random.default_rng(5).choice(S, min(ns, len(S)), replace=False)])); J = []; C = stim.Circuit.from_file(circ)
    for k in np.unique(sel // ch): D, O = C.compile_detector_sampler(seed=s0 + int(k)).sample(ch, separate_observables=True); J += [(D[i - k * ch].astype(np.uint8), O[i - k * ch]) for i in sel[sel // ch == k]]
    with Pool(pr, initializer=init, initargs=(circ,)) as p: R = p.map(work, J, chunksize=32)
    assert ([r[4] for r in R] == f[sel]).all(), 'replay mismatch'; I = np.array([r[0] for r in R]); W = np.array([r[1] for r in R])
    print(c, len(sel), f'replayed {time.time()-t:.0f}s; prefix property: iterations nondecreasing {(np.diff(I) >= 0).all(1).mean():.2%}, weight nonincreasing {(np.diff(W) <= 1e-4).all(1).mean():.2%}'); pickle.dump(dict(sel=sel, it=I, w=W, first=np.array([r[2][0] for r in R]), nch=np.array([r[3] for r in R]), fail=f[sel], N=int(ok.sum())), open(f'logs/uniform/sig_{c}.pkl', 'wb'))
else:
    import lgq; o = open('logs/uniform/signals.txt', 'w'); M = (1, 2, 5)
    def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
    for c in sys.argv[2:]:
        d = pickle.load(open(f'logs/uniform/sig_{c}.pkl', 'rb')); f = d['fail']; F, N = f.sum(), d['N']; ht = (N - F) / (~f).sum(); circ = source(c)[0]; H, L, q = dem_matrices(stim.Circuit.from_file(circ)); w = np.log((1 - q) / q)
        if c[0] == 'u': u = pickle.load(open(f'logs/uniform/{c[1:]}.pkl', 'rb')); e = np.cumsum(u['len']); sup = [u['flat'][e[i] - u['len'][i]:e[i]].astype(np.int32) for i in d['sel']]
        else: R = pickle.load(open(f'logs/final/{c}.pkl', 'rb'))['res']; sup = [np.asarray(R[i]['sup'], np.int32) for i in d['sel']]
        Z = pickle.load(open({'u7': 'logs/uniform/lib72.pkl', 'u1': 'logs/uniform/lib144.pkl', '72': 'lib72_relay_learned.pkl'}[c[:2]], 'rb'))['lib']; LG = lgq.batch(lgq.build([tuple(z) for z in Z], w, H.shape[1]), sup, reps=1)[0]; wb = d['w'][:, 4]; ch = d['nch'] > 0
        p(f'== {c}: {F} fails of {N}; each sampled success stands for {ht:.1f} shots. class changed among best-of-1..5: fails {ch[f].mean():.1%}, successes {ch[~f].mean():.2%} (flags {(ch[f].sum() + ch[~f].sum()*ht)/N:.2%} of shots)')
        for n, k in (('LG', LG), ('weight', -wb), ('iterations', -d['it'][:, 4].astype(float)), ('iterations to 1st solution', -d['it'][:, 0].astype(float)), ('class changed', -d['nch'].astype(float)), ('weight drop first->best', -(d['w'][:, 0] - wb)), ('class changed, then LG', np.where(ch, -1e6, 0) + LG)):
            r = np.lexsort((-wb, k)); cw = np.cumsum(np.where(f[r], 1, ht)); p(f'  {n:27s} ' + '  '.join(f'{m}x: {f[r][cw <= m * F].sum()/F:6.1%}' for m in M) + f'  1% of shots: {f[r][cw <= .01 * N].sum()/F:6.1%}')
