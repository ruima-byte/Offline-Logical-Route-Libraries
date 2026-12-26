"""Sliding-window decoding with a streaming library gap (BB72, SI1000).  A 6-round library is moved to the long circuit by time shifts only (no new learning).
Window = W detector rounds, commit C; a fault is committed in the window where its earliest detector is in the commit region. LG is a minimum over routes, so it can be
updated after each commit with the routes that have just become complete; the final value equals the whole-block LG of the committed output.
usage: window.py setup ROUNDS LIB  |  run ROUNDS DEC SHOTS SEED0 PROCS OUT [W C]"""
import sys, time, pickle, numpy as np, stim, scipy.sparse as sp
from multiprocessing import Pool
SRC = 'circuits/bb72_r6_Z_x1.stim'
def long_circuit(R):
    c = stim.Circuit.from_file(SRC); o = stim.Circuit()
    for i in c: o.append(stim.CircuitRepeatBlock(i.repeat_count + R - 6, i.body_copy()) if i.name == 'REPEAT' else i)
    return o
def model(c):
    P = {}
    for i in c.detector_error_model(decompose_errors=False).flattened():
        if i.type != 'error': continue
        u = i.args_copy()[0]; D, O = set(), set()
        for t in i.targets_copy(): (D if t.is_relative_detector_id() else O).__ixor__({t.val})
        k = (tuple(sorted(D)), tuple(sorted(O))); v = P.get(k, 0.); P[k] = v * (1 - u) + u * (1 - v)
    P.pop(((), ()), None); K = sorted(P); q = np.array([P[k] for k in K]); co = c.get_detector_coordinates(); X = [tuple(co[i]) for i in range(c.num_detectors)]
    return K, q, X
def mats(K, m, l): f = lambda n, s: sp.csc_matrix((np.ones(sum(len(k[s]) for k in K), np.int32), ([v for k in K for v in k[s]], [j for j, k in enumerate(K) for _ in k[s]])), shape=(n, len(K))); return f(m, 0), f(l, 1)
def windows(K, X, R, W, C):   # list of (detector ids, committed fault ids, all fault groups)
    T = np.array([x[2] for x in X]).astype(int); first = np.array([min(T[list(k[0])]) for k in K]); last = np.array([max(T[list(k[0])]) for k in K]); out = []; t = 0; end = T.max() + 1
    while True:
        fin = t + W >= end; hi = end if fin else t + W; ch = end if fin else t + C; det = np.nonzero((T >= t) & (T < hi))[0]; com = np.nonzero((first >= t) & (first < ch))[0]; assert (last[com] < hi).all(); out.append((det, com, np.nonzero((first >= ch) & (first < hi))[0]))
        if fin: return out
        t += C
G = {}
def init(R, dec, W, C):
    c = long_circuit(R); K, q, X = model(c); H, L = mats(K, len(X), c.num_observables); w = np.log((1 - q) / q); D = []
    for det, com, oth in windows(K, X, R, W, C):
        pos = {d: i for i, d in enumerate(det)}; M = {}
        for j in oth: k = tuple(pos[d] for d in K[j][0] if d in pos); v = M.get(k, 0.); M[k] = v * (1 - q[j]) + q[j] * (1 - v)
        cols = [tuple(pos[d] for d in K[j][0]) for j in com] + list(M); pr = np.concatenate([q[com], np.array(list(M.values()))]) if M else q[com]
        h = sp.csr_matrix((np.ones(sum(map(len, cols)), np.uint8), ([v for x in cols for v in x], [j for j, x in enumerate(cols) for _ in x])), shape=(len(det), len(cols)))
        if dec == 'relay': import relay_bp; r = relay_bp.RelayDecoderF32(h, error_priors=pr.astype(np.float64), gamma0=.1, pre_iter=80, num_sets=300, set_max_iter=60, gamma_dist_interval=(-.24, .66), stop_nconv=5); f = lambda s, r=r: (lambda x: (np.asarray(x.decoding), x.iterations))(r.decode_detailed(s))
        else: from ldpc import BpLsdDecoder; b = BpLsdDecoder(h, error_channel=list(pr), max_iter=30, bp_method='minimum_sum', ms_scaling_factor=.625, schedule='parallel', lsd_method='lsd_cs', lsd_order=0); f = lambda s, b=b: (b.decode(s), 0)
        D.append((det, com, f))
    G.update(c=c, H=H, Hr=H.tocsr(), L=L.tocsr(), D=D, n=len(K))
def work(a):
    seed, n = a; S, O = G['c'].compile_detector_sampler(seed=seed).sample(n, separate_observables=True); out = []
    for s0, o in zip(S.astype(np.int32), O.astype(np.int32)):
        s = s0.copy(); e = np.zeros(G['n'], np.int32); it, tm = [], []
        for det, com, f in G['D']:
            t = time.perf_counter(); x, i = f(s[det].astype(np.uint8)); y = com[np.nonzero(x[:len(com)])[0]]; e[y] = 1
            for j in y: s[G['H'].indices[G['H'].indptr[j]:G['H'].indptr[j + 1]]] ^= 1
            tm.append(time.perf_counter() - t); it.append(i)
        out.append((np.nonzero(e)[0].astype(np.int32), not s.any(), bool((G['L'] @ e % 2 != o).any()), it, tm))
    return out
if __name__ == '__main__':
    R = int(sys.argv[2])
    if sys.argv[1] == 'setup':
        c6 = stim.Circuit.from_file(SRC); from dem import dem_matrices; _, _, _, k6 = dem_matrices(c6, return_keys=True); co = c6.get_detector_coordinates(); X6 = [tuple(co[i]) for i in range(c6.num_detectors)]; c = long_circuit(R); K, q, X = model(c); H, L = mats(K, len(X), c.num_observables)
        pos = {x: i for i, x in enumerate(X)}; assert len(pos) == len(X); kid = {k: j for j, k in enumerate(K)}; Z = [tuple(z) for z in pickle.load(open(sys.argv[3], 'rb'))['lib']]; lib = set()
        for dt in range(-6, R + 1):
            mp = {}
            for j in {j for z in Z for j in z}:
                d = [pos.get((*X6[v][:2], X6[v][2] + dt, *X6[v][3:]), -1) for v in k6[j][0]]
                if -1 not in d: mp[j] = kid.get((tuple(sorted(d)), tuple(sorted(k6[j][1]))))
            new = {tuple(sorted(mp[j] for j in z)) for z in Z if all(mp.get(j) is not None for j in z)}
            for z in new - lib:
                v = np.zeros(len(K), np.int32); v[list(z)] = 1
                if not (H @ v % 2).any() and (L @ v % 2).any(): lib.add(z)
        print(f'{R} rounds: detectors {len(X)}, faults {len(K)}; {len(Z)} routes -> {len(lib)}'); pickle.dump(dict(rounds=R, lib=sorted(lib)), open(sys.argv[4], 'wb'))
    else:
        dec, n, s0, pr, out = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]; W, C = map(int, sys.argv[8:10]) if len(sys.argv) > 8 else (6, 3); t = time.time()
        with Pool(pr, initializer=init, initargs=(R, dec, W, C)) as p: r = [x for y in p.imap(work, [(s0 + i, 250) for i in range(n // 250)]) for x in y]
        ok = np.array([x[1] for x in r]); f = np.array([x[2] for x in r]); tm = np.array([x[4] for x in r]) * 1e3; pickle.dump(dict(R=R, dec=dec, W=W, C=C, seed0=s0, res=r), open(out, 'wb'))
        print(f'{dec} R={R} W={W} C={C}: {len(r)} shots, syndrome not matched {(~ok).sum()}, fails among matched {(f & ok).sum()}; per-window ms mean {tm.mean():.1f} p50 {np.median(tm):.1f} p99 {np.quantile(tm, .99):.1f}; windows {tm.shape[1]}; {time.time()-t:.0f}s')
