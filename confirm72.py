"""Fresh-seed confirmation of applications A and B on BB72 + Relay-BP (rules: log 7r). usage: confirm72.py FILE.pkl LIB PROCS -> logs/confirm/{tag}.txt"""
import sys, os, time, pickle, numpy as np, stim, scipy.sparse as sp, lgq
from multiprocessing import Pool
from dem import dem_matrices
from overlap_eval import rk
G = {}
def init(path):
    import relay_bp; H, L, q = dem_matrices(stim.Circuit.from_file(path)); G.update(H=sp.csr_matrix(H, dtype=np.int32), L=sp.csr_matrix(L, dtype=np.int32), w=np.log((1 - q) / q))
    G['d'] = relay_bp.RelayDecoderF32(sp.csr_matrix(H, dtype=np.uint8), error_priors=np.asarray(q, np.float64), gamma0=0.1, pre_iter=80, num_sets=300, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=50)
def work(a):
    s, o, base, wb, f = a; b = np.zeros(G['H'].shape[1], np.int32); b[base] = 1; assert ((G['H'] @ b) % 2 == s).all() and (((G['L'] @ b) % 2 != o).any()) == f, 'replay mismatch'
    e = np.asarray(G['d'].decode_detailed(s).decoding, np.int32); ok = ((G['H'] @ e) % 2 == s).all()
    return bool(((G['L'] @ e) % 2 != o).any()) if ok and G['w'][e == 1].sum() < wb - 1e-4 else f
if __name__ == '__main__':
    fn, lib, pr = sys.argv[1], sys.argv[2], int(sys.argv[3]); tag = os.path.basename(fn)[:-4]; d = pickle.load(open(fn, 'rb')); H, L, q = dem_matrices(stim.Circuit.from_file(d['circuit'])); w = np.log((1 - q) / q); ok = d['ok']; e = np.cumsum(d['len']); c0 = np.concatenate([[0], np.cumsum(w[d['flat']])]); wb = (c0[e] - c0[e - d['len']])[ok]; f = d['fail'][ok]; gi = np.nonzero(ok)[0]
    sup = [d['flat'][b - n:b].astype(np.int32) for b, n, k in zip(e, d['len'], ok) if k]; N, F = len(f), int(f.sum()); LG = lgq.batch(lgq.build([tuple(z) for z in pickle.load(open(lib, 'rb'))['lib']], w, H.shape[1]), sup, reps=1)[0]
    r = {'LG': rk(LG, wb), 'iterations': rk(-d['iters'][ok].astype(float), wb), 'weight': rk(-wb, wb)}; r['union'] = rk(np.minimum(r['LG'], r['iterations']).astype(float), wb); take = f.copy()
    for k in r.values(): take |= k < max(5 * F, round(.01 * N))
    sel = np.nonzero(take)[0]; C = stim.Circuit.from_file(d['circuit']); J = []; ch = 500
    for k in np.unique(gi[sel] // ch): D, O = C.compile_detector_sampler(seed=d['seed0'] + int(k)).sample(ch, separate_observables=True); J += [(D[gi[i] - k * ch].astype(np.uint8), O[gi[i] - k * ch].astype(np.int32), sup[i], wb[i], bool(f[i])) for i in sel[gi[sel] // ch == k]]
    t = time.time()
    with Pool(pr, initializer=init, initargs=(d['circuit'],)) as p: a = np.array(p.map(work, J, chunksize=4))
    os.makedirs('logs/confirm', exist_ok=True); pickle.dump(dict(sel=sel, after=a, r=r, fail=f), open(f'logs/confirm/{tag}_dec.pkl', 'wb')); o = open(f'logs/confirm/{tag}.txt', 'w')
    def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
    fs = f[sel].astype(int); net = fs - a.astype(int); W = np.random.default_rng(1).poisson(1, (4000, len(sel))).astype(np.int32); ci = lambda v, s=1.: '[%+.1f,%+.1f]' % tuple(np.quantile(W @ v * s, [.025, .975]))
    p(f"== {tag} {d['circuit']}: {len(ok)} shots, not converged {(~ok).sum()} (fail {d['fail'][~ok].sum()}); converged {N}, fails {F} ({F/N:.4%}); re-decoded {len(sel)} in {time.time()-t:.0f}s; all fails re-decoded: repaired {(net == 1).sum()}")
    for m, B in (('2x', 2 * F), ('5x', 5 * F), ('1%', round(.01 * N))):
        T = {k: (x[sel] < B).astype(int) for k, x in r.items()}; A = {k: x * fs for k, x in T.items()}; V = {k: x * net for k, x in T.items()}
        for k in r: p(f'  {m} {k:10s} caught {A[k].sum()/F:6.1%}   fixed {(V[k] == 1).sum()} broken {(V[k] == -1).sum()} net {V[k].sum()} {ci(V[k])} -> {F - V[k].sum()} left')
        for x, y in (('LG', 'weight'), ('LG', 'iterations'), ('union', 'LG'), ('union', 'iterations')): p(f'     {x} - {y}: caught {ci(A[x] - A[y], 100 / F)} pts, net {ci(V[x] - V[y])}')
