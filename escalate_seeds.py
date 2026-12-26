"""Application B with Relay-BP as base: re-decode flagged shots with Relay-BP under other seeds and keep the lightest valid solution (base output included).
Exploratory, final-evaluation shots.  usage: escalate_seeds.py CELL PROCS -> logs/escalate_relay/seeds_CELL.{pkl,txt}
Strong decoders: best of base + first K extra seeds (stop_nconv 5), K = 1, 3, 10; or one run with stop_nconv = 50 (same seed as base).
Runs on: all failures and every shot in the top 1% of any trigger, so fixed and broken are exact counts for each trigger."""
import sys, os, time, pickle, numpy as np, stim, scipy.sparse as sp, lgq
from multiprocessing import Pool
from dem import dem_matrices
G = {}; KS = (1, 3, 10)
def init(path):
    import relay_bp; H, L, q = dem_matrices(stim.Circuit.from_file(path)); G.update(H=sp.csr_matrix(H, dtype=np.int32), L=sp.csr_matrix(L, dtype=np.int32), w=np.log((1 - q) / q)); Hc = sp.csr_matrix(H, dtype=np.uint8)
    mk = lambda seed, nc: relay_bp.RelayDecoderF32(Hc, error_priors=np.asarray(q, np.float64), gamma0=0.1, pre_iter=80, num_sets=300, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=nc, seed=seed)
    G['d'] = [mk(s, 5) for s in range(1, max(KS) + 1)] + [mk(0, 50)]
def work(s):
    out = []
    for d in G['d']:
        t = time.perf_counter(); e = np.asarray(d.decode_detailed(s).decoding, np.int32); t = time.perf_counter() - t; ok = ((G['H'] @ e) % 2 == s).all()
        out.append((float(G['w'][e == 1].sum()) if ok else np.inf, tuple(((G['L'] @ e) % 2).tolist()), t))
    return out
if __name__ == '__main__':
    from lib_study import cell, OWN; from overlap_eval import rk
    c = sys.argv[1]; D = cell(c); wb, f, R = D['wb'], D['fail'], D['R']; N, F = len(f), f.sum(); LG = lgq.batch(lgq.build([tuple(z) for z in pickle.load(open(OWN[c] + '.pkl', 'rb'))['lib']], D['w'], D['H'].shape[1]), D['sups'], reps=1)[0]
    r = {'library gap': rk(LG, wb), 'iterations': rk(-np.array([x['iters'] for x in R], float), wb), 'weight': rk(-wb, wb)}; r['union'] = rk(np.minimum(r['library gap'], r['iterations']).astype(float), wb)
    take = f.copy()
    for k in r.values(): take |= k < round(.01 * N)
    A = pickle.load(open(f'logs/final/{c}.pkl', 'rb'))['args']; C = stim.Circuit.from_file(A['circuit']); ch = A['chunk']; sel = np.nonzero(take)[0]; J = []
    for k in np.unique(sel // ch): d, _ = C.compile_detector_sampler(seed=A['seed0'] + int(k)).sample(ch, separate_observables=True); J += [d[i - k * ch].astype(np.uint8) for i in sel[sel // ch == k]]
    assert all(J[i].sum() == R[g]['ndet'] for i, g in enumerate(sel)); t0 = time.time()
    with Pool(int(sys.argv[2]), initializer=init, initargs=(A['circuit'],)) as p: X = p.map(work, J, chunksize=4)
    pickle.dump(dict(sel=sel, X=X, r=r, fail=f), open(f'logs/escalate_relay/seeds_{c}.pkl', 'wb')); o = open(f'logs/escalate_relay/seeds_{c}.txt', 'w')
    def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
    T = np.array([[y[2] for y in x] for x in X]); p(f'== {c}: {N} shots, {F} fails; re-decoded {len(sel)} shots, {time.time()-t0:.0f}s; mean ms per run (loaded): stop5 {T[:, :-1].mean()*1e3:.0f}, stop50 {T[:, -1].mean()*1e3:.0f}')
    for nm, idx in [(f'best of base + {K} seeds', range(K)) for K in KS] + [('stop_nconv 50', [len(X[0]) - 1])]:
        a = f.copy(); lighter = np.zeros(N, bool)
        for g, x in zip(sel, X):
            b = min((x[i] for i in idx), key=lambda y: y[0])
            if b[0] < wb[g] - 1e-4: lighter[g] = True; a[g] = b[1] != tuple(R[g]['true'])
        p(f' {nm}: of all {F} fails, lighter solution found {(lighter & f).sum()}, repaired {(f & ~a).sum()}')
        for n, k in r.items(): p(f'   {n:12s}' + '  '.join(f'{m}: caught {(g & f).sum()} fixed {(g & f & ~a).sum()} broken {(g & ~f & a).sum()} -> {F - (g & f & ~a).sum() + (g & ~f & a).sum()} left' for m, B in (('2x', 2 * F), ('5x', 5 * F), ('1%', round(.01 * N))) for g in [k < B]))
