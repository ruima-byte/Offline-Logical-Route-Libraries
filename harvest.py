"""Partial logical-fault library from decoder failures: sample DEM errors (stim, return_errors), decode with BP-LSD,
residual r = e_true + e_hat is undetectable; on failures it is logical. Shrink r to its minimum-weight logical
sub-combination (enumerate the GF(2) cycle space of H restricted to supp(r) when small)."""
import argparse, pickle, time, numpy as np, stim, scipy.sparse as sp
from multiprocessing import Pool
from dem import dem_matrices
from bb import nullspace
ap = argparse.ArgumentParser(); ap.add_argument('--circuit'); ap.add_argument('--shots', type=int); ap.add_argument('--seed', type=int)
ap.add_argument('--procs', type=int, default=1); ap.add_argument('--out'); ap.add_argument('--dec', default='lsd', choices=['lsd', 'relay'])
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
def init():
    from ldpc import BpLsdDecoder
    _, H, L, q, _ = load(); G.update(H=H, L=L, w=np.log((1 - q) / q))
    if a.dec == 'lsd':
        G['dec'] = BpLsdDecoder(sp.csr_matrix(H), error_channel=list(q), max_iter=30, bp_method='minimum_sum', ms_scaling_factor=0.625,
                                schedule='parallel', lsd_method='lsd_cs', lsd_order=0)
    else:   # same Relay-BP settings as probe_relay.py
        import relay_bp
        rd = relay_bp.RelayDecoderF32(sp.csr_matrix(H, dtype=np.uint8), error_priors=np.asarray(q, np.float64), gamma0=0.1, pre_iter=80,
                                      num_sets=300, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=5)
        class W:
            def decode(self, s): return np.asarray(rd.decode_detailed(s).decoding, np.uint8)
        G['dec'] = W()
def shrink(r, H, L, w):
    sup = np.nonzero(r)[0]; Hs = H[:, sup]; rows = np.nonzero(Hs.any(1))[0]
    N = nullspace(Hs[rows] % 2) if len(rows) else np.eye(len(sup), dtype=np.uint8)
    N = np.atleast_2d(np.asarray(N, np.uint8)); k = N.shape[0]
    if k > 18: return tuple(sup.tolist()), k
    best, bw = None, np.inf
    for m in range(1, 1 << k):
        v = np.zeros(len(sup), np.uint8)
        for b in range(k):
            if m >> b & 1: v ^= N[b]
        if not ((L[:, sup] @ v) % 2).any(): continue
        ww = w[sup][v == 1].sum()
        if ww < bw: bw, best = ww, v
    return tuple(sup[best == 1].tolist()), k
def work(arg):
    s, e_true = arg; H, L, w = G['H'], G['L'], G['w']
    e = G['dec'].decode(s.astype(np.uint8)); r = (e ^ e_true).astype(np.uint8)
    if not ((L @ r) % 2).any(): return None
    if a.dec == 'relay' and ((H @ r) % 2).any(): return None   # not converged: the decoder flags it itself
    assert not ((H @ r) % 2).any()
    return dict(raw=int(r.sum()), r=tuple(np.nonzero(r)[0].tolist()))  # local shrink done in build_lib144.py
if __name__ == '__main__':
    dem, H, L, q, imap = load()
    det, obs, err = dem.compile_sampler(seed=a.seed).sample(a.shots, return_errors=True)
    E = np.zeros((a.shots, H.shape[1]), np.uint8)
    for i in range(err.shape[1]): E[:, imap[i]] ^= err[:, i]
    assert ((E @ H.T) % 2 == det).all()
    t = time.time()
    with Pool(a.procs, initializer=init) as pool: out = pool.map(work, list(zip(det, E)), chunksize=4)
    out = [o for o in out if o]; print(f'{a.shots} shots {time.time()-t:.0f}s; failures {len(out)}; '
        f'raw wt median {np.median([o["raw"] for o in out]) if out else 0}; ', flush=True)
    pickle.dump(dict(args=vars(a), out=out), open(a.out, 'wb'))
