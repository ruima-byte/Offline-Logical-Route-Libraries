"""Library-gap probe: per shot BP-LSD baseline, cluster-LLR norm, conventional/anchored forced gap (12 forced BP-OSD-0 runs;
BP-LSD forced runs took ~0.76 s each because the dense logical row blows up clusters).
Library gap computed later (analyze.py). Output npz + pickled supports."""
import sys, os, time, argparse, pickle, numpy as np, stim, scipy.sparse as sp
from multiprocessing import Pool
from dem import dem_matrices
TD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'third_party', 'tropidist')
ap = argparse.ArgumentParser(); ap.add_argument('--circuit', default=os.path.join(TD, 'circuits', 'bb72_r6_Z.stim'))
ap.add_argument('--shots', type=int, default=200); ap.add_argument('--seed', type=int, default=11)
ap.add_argument('--procs', type=int, default=1); ap.add_argument('--out', default='logs/probe.pkl')
ap.add_argument('--max_iter', type=int, default=30); ap.add_argument('--forced', type=int, default=1)
ap.add_argument('--base', default='lsd', choices=['lsd', 'osd0'])  # osd0 = Wang-Coveney fast path: BP (20 it) + OSD-0
a = ap.parse_args()
G = {}
def init(path, max_iter, base='lsd'):
    from ldpc import BpLsdDecoder, BpOsdDecoder
    c = stim.Circuit.from_file(path); H, L, q = dem_matrices(c)
    kw = dict(max_iter=max_iter, bp_method='minimum_sum', ms_scaling_factor=0.625, schedule='parallel', lsd_method='lsd_cs', lsd_order=0)
    G['H'], G['L'], G['q'] = H, L, q; G['w'] = np.log((1 - q) / q)
    if base == 'lsd':
        G['dec'] = BpLsdDecoder(sp.csr_matrix(H), error_channel=list(q), **kw); G['dec'].set_do_stats(True)
    else:
        G['dec'] = BpOsdDecoder(sp.csr_matrix(H), error_channel=list(q), max_iter=20, bp_method='minimum_sum', ms_scaling_factor=0.625,
                                schedule='parallel', osd_method='osd0', osd_order=0)
    G['base'] = base
    fkw = dict(max_iter=max_iter, bp_method='minimum_sum', ms_scaling_factor=0.625, schedule='parallel', osd_method='osd0', osd_order=0)
    G['fdec'] = [BpOsdDecoder(sp.csr_matrix(np.vstack([H, L[i:i+1]])), error_channel=list(q), **fkw) for i in range(L.shape[0])]
def cluster_llr(stats, w, alpha=2):
    tot = 0.0
    for c in stats['individual_cluster_stats'].values():
        if c['absorbed_by_cluster'] == -1 and c['final_bits']:
            tot += float(w[c['final_bits']].sum()) ** alpha
    return tot ** (1 / alpha) / float(w.sum())
def work(arg):
    s, o = arg; H, L, w = G['H'], G['L'], G['w']
    t0 = time.perf_counter()
    e = G['dec'].decode(s.astype(np.uint8)); conv = G['dec'].converge
    ok = int(((H @ e) % 2 == s).all())
    lam = (L @ e) % 2; wb = float(w[e == 1].sum())
    cl = cluster_llr(G['dec'].statistics, w) if G['base'] == 'lsd' else float('nan')
    dH = int((np.asarray(G['dec'].bp_decoding, np.uint8) ^ e).sum())   # Wang-Coveney disagreement |e_BP xor e_final|
    t1 = time.perf_counter()
    cands = []
    if a.forced:
        for i in range(L.shape[0]):
            ss = np.concatenate([s, [1 ^ lam[i]]]).astype(np.uint8)
            ef = G['fdec'][i].decode(ss)
            if ((H @ ef) % 2 == s).all() and (L[i] @ ef) % 2 == 1 ^ lam[i]:
                cands.append((float(w[ef == 1].sum()), tuple(((L @ ef) % 2).tolist()), np.nonzero(ef)[0].astype(np.int32)))
    t2 = time.perf_counter()
    return dict(sup=np.nonzero(e)[0].astype(np.int32), ok=ok, conv=int(conv), lam=tuple(lam.tolist()), true=tuple(o.astype(int).tolist()),
                wb=wb, cl=cl, dH=dH, ndet=int(s.sum()), cands=cands, t_base=t1 - t0, t_forced=t2 - t1)
if __name__ == '__main__':
    c = stim.Circuit.from_file(a.circuit)
    D, O = c.compile_detector_sampler(seed=a.seed).sample(a.shots, separate_observables=True)
    t = time.time()
    with Pool(a.procs, initializer=init, initargs=(a.circuit, a.max_iter, a.base)) as pool:
        res = pool.map(work, list(zip(D, O)), chunksize=8)
    print(f'{a.shots} shots in {time.time()-t:.0f}s', flush=True)
    pickle.dump(dict(args=vars(a), res=res), open(a.out, 'wb'))
