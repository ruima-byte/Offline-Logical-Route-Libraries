"""Library hit rate on fresh failures with known true errors (seed disjoint from train/dev/final: 9000+).
Sample DEM errors (stim return_errors), decode, keep failures; residual r = e_true + e_hat (undetectable, logical).
Per failure record:
  LGr   : min over library routes z with L z = L r of w(e_hat + z) - w(e_hat)   (best right-class alternative the library offers)
  hit   : LGr <= w(e_true) - w(e_hat), i.e. the library offers a right-class alternative at least as light as the actual error
  fixz  : the LG argmin route z* moves e_hat into the true class
  subopt: w(e_hat) > w(e_true): certified decoder-suboptimal (the true class has a lighter representative than the output)
  LG, w_hat, w_true, |r|
usage: python3 hit_rate.py --circuit C --dec {lsd,relay} --lib LIB --shots N --seed S --procs P --out OUT"""
import argparse, pickle, time, numpy as np, stim, scipy.sparse as sp
from multiprocessing import Pool
from dem import dem_matrices
import lgq
from bb import nullspace
ap = argparse.ArgumentParser(); ap.add_argument('--circuit'); ap.add_argument('--dec', choices=['lsd', 'relay']); ap.add_argument('--lib', action='append')
ap.add_argument('--shots', type=int); ap.add_argument('--seed', type=int); ap.add_argument('--procs', type=int, default=8); ap.add_argument('--out')
ap.add_argument('--chunk', type=int, default=20000)
a = ap.parse_args(); G = {}
def load():
    c = stim.Circuit.from_file(a.circuit); dem = c.detector_error_model(decompose_errors=False)
    H, L, q, keys = dem_matrices(c, return_keys=True); kidx = {k: j for j, k in enumerate(keys)}; imap = []
    for inst in dem.flattened():
        if inst.type != 'error': continue
        d_, o_ = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id(): d_.append(t.val)
            elif t.is_logical_observable_id(): o_.append(t.val)
        imap.append(kidx[(tuple(sorted(d_)), tuple(sorted(o_)))])
    return dem, H, L, q, np.array(imap)
def init():   # decoder settings identical to probe.py / probe_relay.py
    _, H, L, q, _ = load(); G.update(H=H, L=L)
    if a.dec == 'lsd':
        from ldpc import BpLsdDecoder
        d = BpLsdDecoder(sp.csr_matrix(H), error_channel=list(q), max_iter=30, bp_method='minimum_sum', ms_scaling_factor=0.625,
                         schedule='parallel', lsd_method='lsd_cs', lsd_order=0); G['f'] = lambda s: np.asarray(d.decode(s), np.uint8)
    else:
        import relay_bp
        d = relay_bp.RelayDecoderF32(sp.csr_matrix(H, dtype=np.uint8), error_priors=np.asarray(q, np.float64), gamma0=0.1, pre_iter=80,
                                     num_sets=300, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=5)
        G['f'] = lambda s: np.asarray(d.decode_detailed(s).decoding, np.uint8)
def core(r, H, L, w, kmax=16):
    """Minimum-weight logical sub-combination of the residual r (GF(2) cycle space of H restricted to supp r); None if too big."""
    sup = np.nonzero(r)[0]; Hs = H[:, sup]; rows = np.nonzero(Hs.any(1))[0]
    N = np.atleast_2d(np.asarray(nullspace(Hs[rows] % 2) if len(rows) else np.eye(len(sup)), np.uint8)); k = N.shape[0]
    if k > kmax: return None, k
    C = ((np.arange(1, 1 << k)[:, None] >> np.arange(k)) & 1).astype(np.uint8); V = (C @ N) % 2
    lg_ = ((V @ L[:, sup].T.astype(np.int64)) % 2).any(1); W = V @ w[sup]; W[~lg_] = np.inf; b = int(np.argmin(W))
    return tuple(sup[V[b] == 1].tolist()), k
def work(arg):
    s, e_true = arg; e = G['f'](s.astype(np.uint8)); r = e ^ e_true
    if not ((G['L'] @ r) % 2).any(): return None
    return (np.nonzero(e)[0].astype(np.int32), np.nonzero(e_true)[0].astype(np.int32), int(((G['H'] @ e) % 2 == s).all()))
if __name__ == '__main__':
    dem, H, L, q, imap = load(); w = np.log((1 - q) / q); Ls = sp.csc_matrix(L); n = H.shape[1]; fails = []; t = time.time()
    with Pool(a.procs, initializer=init) as pool:
        for k in range(0, a.shots, a.chunk):
            m = min(a.chunk, a.shots - k)
            det, obs, err = dem.compile_sampler(seed=a.seed + k // a.chunk).sample(m, return_errors=True)
            E = np.zeros((m, n), np.uint8)
            for i in range(err.shape[1]): E[:, imap[i]] ^= err[:, i]
            fails += [f for f in pool.map(work, list(zip(det, E)), chunksize=8) if f]
            print(f'{k + m} shots, {len(fails)} fails, {time.time() - t:.0f}s', flush=True)
    cores = [core(np.bincount(np.concatenate([f[0], f[1]]), minlength=n) % 2, H, L, w) for f in fails]
    out = dict(args=vars(a), N=a.shots, fails=fails, cores=cores, libs={})
    for lib in a.lib:
        Z = pickle.load(open(lib, 'rb'))['lib']; I = lgq.build(Z, w, n)
        M = sp.csr_matrix((np.ones(sum(map(len, Z))), np.concatenate([list(z) for z in Z]), np.cumsum([0] + [len(z) for z in Z])), shape=(len(Z), n))
        zlen = np.diff(M.indptr); LZ = np.array((M @ Ls.T).toarray() % 2, np.uint8)
        LG, arg, _ = lgq.batch(I, [f[0] for f in fails], reps=1); rows = []; Zset = set(map(tuple, Z))
        for (sh, st, ok), g, z, (cz, ck) in zip(fails, LG, arg, cores):
            eh = np.zeros(n, np.uint8); eh[sh] = 1; et = np.zeros(n, np.uint8); et[st] = 1; r = eh ^ et; Lr = (L @ r) % 2
            vals = I['wz'] - 2 * np.asarray(M @ (w * eh)).ravel(); right = (LZ == Lr).all(1)
            LGr = float(vals[right].min()) if right.any() else np.inf; wh, wt = float(w[sh].sum()), float(w[st].sum())
            rows.append(dict(LG=float(g), LGr=LGr, hit=LGr <= wt - wh + 1e-9, fixz=bool((LZ[z] == Lr).all()), w_hat=wh, w_true=wt, r=int(r.sum()), ok=ok,
                             core_len=len(cz) if cz else -1, core_in=(cz in Zset) if cz else None, nulldim=ck))
        out['libs'][lib] = rows
        R = rows; so = np.array([x['w_hat'] > x['w_true'] for x in R]); hit = np.array([x['hit'] for x in R])
        print(f'{lib}: fails {len(R)}  hit {hit.mean():.1%}  fixz {np.mean([x["fixz"] for x in R]):.1%}  certified-suboptimal {so.mean():.1%} '
              f'(hit among suboptimal {hit[so].mean() if so.any() else 0:.1%}, among rest {hit[~so].mean() if (~so).any() else 0:.1%})', flush=True)
        ci = [x['core_in'] for x in R if x['core_in'] is not None]
        print(f'   residual core found for {len(ci)}/{len(R)}; core in library {np.mean(ci) if ci else 0:.1%}; core length median '
              f'{np.median([x["core_len"] for x in R if x["core_len"] > 0]) if ci else 0}', flush=True)
    pickle.dump(out, open(a.out, 'wb'))
