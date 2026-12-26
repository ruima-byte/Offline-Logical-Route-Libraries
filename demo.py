"""Two-minute demo: sample BB72 (SI1000), decode with BP-LSD, score every output with the library gap, compare with solution weight.
usage: python3 demo.py [SHOTS]"""
import sys, pickle, time, numpy as np, scipy.sparse as sp, stim, lgq
from ldpc import BpLsdDecoder
from dem import dem_matrices
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
c = stim.Circuit.from_file('circuits/bb72_r6_Z_x1.stim'); H, L, q = dem_matrices(c); w = np.log((1 - q) / q)
det, obs = c.compile_detector_sampler(seed=1).sample(N, separate_observables=True)
dec = BpLsdDecoder(sp.csr_matrix(H), error_channel=list(q), max_iter=30, bp_method='minimum_sum', ms_scaling_factor=0.625, schedule='parallel', lsd_method='lsd_cs', lsd_order=0)
t = time.time(); out = [np.nonzero(dec.decode(s.astype(np.uint8)))[0].astype(np.int32) for s in det]; t = time.time() - t
fail = np.array([((L[:, e].sum(1) % 2) != o).any() for e, o in zip(out, obs)])
lib = [tuple(z) for z in pickle.load(open('lib72_r6_x2_learned.pkl', 'rb'))['lib']]
gap, route, ns = lgq.batch(lgq.build(lib, w, H.shape[1]), out); weight = np.array([w[e].sum() for e in out]); F = int(fail.sum())
print(f'{N} shots, {F} failures; decoding {t / N * 1e3:.1f} ms per shot, library gap {ns.mean() / 1e3:.2f} us per shot ({len(lib)} routes)')
for name, order in (('library gap', np.lexsort((-weight, gap))), ('solution weight', np.argsort(-weight, kind='stable'))):
    print(f'{name:16s} discarding {2 * F} shots catches {fail[order[:2 * F]].sum()} of {F} failures')
