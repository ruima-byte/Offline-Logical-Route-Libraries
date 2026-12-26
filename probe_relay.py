"""Relay-BP (IBM relay_bp 0.3, Mueller et al. 2506.01779) as the base decoder; same output fields as probe.py
(cl=nan: Relay-BP has no clusters; cands empty). ok=0 when Relay-BP did not find a syndrome-satisfying solution."""
import os, time, argparse, pickle, numpy as np, stim, scipy.sparse as sp
from multiprocessing import Pool
from dem import dem_matrices
TD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'third_party', 'tropidist')
ap = argparse.ArgumentParser(); ap.add_argument('--circuit', default=os.path.join(TD, 'circuits', 'bb72_r6_Z.stim'))
ap.add_argument('--shots', type=int, default=200); ap.add_argument('--seed', type=int, default=21)
ap.add_argument('--procs', type=int, default=1); ap.add_argument('--out', default='logs/relay.pkl')
ap.add_argument('--num_sets', type=int, default=300); ap.add_argument('--stop_nconv', type=int, default=5)
a = ap.parse_args(); G = {}
def init(path):
    import relay_bp
    c = stim.Circuit.from_file(path); H, L, q = dem_matrices(c); G['H'], G['L'] = H, L; G['w'] = np.log((1 - q) / q)
    G['dec'] = relay_bp.RelayDecoderF32(sp.csr_matrix(H, dtype=np.uint8), error_priors=np.asarray(q, np.float64), gamma0=0.1,
        pre_iter=80, num_sets=a.num_sets, set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=a.stop_nconv)
def work(arg):
    s, o = arg; H, L, w = G['H'], G['L'], G['w']; t0 = time.perf_counter()
    r = G['dec'].decode_detailed(s.astype(np.uint8)); e = np.asarray(r.decoding, np.uint8)
    ok = int(((H @ e) % 2 == s).all()); lam = (L @ e) % 2
    return dict(sup=np.nonzero(e)[0].astype(np.int32), ok=ok, conv=int(r.success), lam=tuple(lam.tolist()),
                true=tuple(o.astype(int).tolist()), wb=float(w[e == 1].sum()), cl=float('nan'), ndet=int(s.sum()),
                cands=[], t_base=time.perf_counter() - t0, t_forced=0.0, iters=int(r.iterations))
if __name__ == '__main__':
    c = stim.Circuit.from_file(a.circuit)
    D, O = c.compile_detector_sampler(seed=a.seed).sample(a.shots, separate_observables=True)
    t = time.time()
    with Pool(a.procs, initializer=init, initargs=(a.circuit,)) as pool: res = pool.map(work, list(zip(D, O)), chunksize=16)
    print(f'{a.shots} shots in {time.time()-t:.0f}s; fails {sum(r["lam"]!=r["true"] for r in res)}; not ok {sum(1-r["ok"] for r in res)}', flush=True)
    pickle.dump(dict(args=vars(a), res=res), open(a.out, 'wb'))
