"""Partial library from harvested failures: local min-weight logical in the detector neighbourhood of each residual
(tropidist exact search on the sub-DEM of columns whose detectors all lie in rows touched by the residual),
plus the certified distance witness; closed under torus translations and time shifts (partial column maps)."""
import sys, time, pickle, argparse, numpy as np, stim
sys.path.insert(0, 'third_party/tropidist'); from cdist import problem as P, search as S
from dem import dem_matrices
ap = argparse.ArgumentParser(); ap.add_argument('--circuit'); ap.add_argument('--harvest', nargs='+'); ap.add_argument('--out')
ap.add_argument('--witness', type=int, nargs='*', default=[]); ap.add_argument('--tlim', type=float, default=60); ap.add_argument('--procs', type=int, default=1)
a = ap.parse_args()
c = stim.Circuit.from_file(a.circuit); H, L, q, keys = dem_matrices(c, return_keys=True); w = np.log((1 - q) / q)
import scipy.sparse as sp; Hs, Ls = sp.csc_matrix(H), sp.csc_matrix(L)
def undet_logical(cols):
    cols = list(cols); return not (np.asarray(Hs[:, cols].sum(1)).ravel() % 2).any() and (np.asarray(Ls[:, cols].sum(1)).ravel() % 2).any()
def local_min(r):
    rows = sorted(set(np.nonzero(H[:, list(r)].any(1))[0].tolist())); out_ = np.ones(H.shape[0], bool); out_[rows] = False
    cols = np.nonzero(~H[out_].any(0))[0]; rmap = {x: i for i, x in enumerate(rows)}
    h = [sum(1 << rmap[x] for x in np.nonzero(H[:, j])[0]) for j in cols]
    l = [sum(1 << o for o in np.nonzero(L[:, j])[0]) for j in cols]
    o = S.distance(P.Problem('loc', len(rows), L.shape[0], h, l, [None] * len(rows)), kmax=40, time_limit=a.tlim)
    if o['distance'] is None: return None
    z = tuple(sorted(int(cols[j]) for j in o['solutions'][0]))
    v = np.zeros(H.shape[1], np.uint8); v[list(z)] = 1; assert not ((H @ v) % 2).any() and ((L @ v) % 2).any()
    return z
seeds = []
for f in a.harvest:
    for o in pickle.load(open(f, 'rb'))['out']: seeds.append(o['r'])
t = time.time()
from multiprocessing import Pool
with Pool(a.procs) as pool: base = {z for z in pool.map(local_min, seeds, chunksize=1) if z}
print(f'{len(seeds)} residuals -> {len(base)} distinct local minima in {time.time()-t:.0f}s; weights {sorted(len(z) for z in base)}', flush=True)
if a.witness: base.add(tuple(sorted(a.witness)))
# translations: detector coords (x, y, t) shifted on the torus (x,y) and in time; partial maps for time
co = c.get_detector_coordinates(); X = np.array([co[i][:3] for i in range(c.num_detectors)])
qc = np.array(list(c.get_final_qubit_coordinates().values())); Px, Py = qc[:, 0].max() + 1, qc[:, 1].max() + 1
pos = {tuple(x): i for i, x in enumerate(X.tolist())}; Ts = sorted(set(X[:, 2]))
dkey = {}
for j, (d, o) in enumerate(keys): dkey.setdefault(tuple(sorted(d)), []).append(j)
def colmap(dx, dy, dt):
    dm = {i: pos.get(((x[0] + dx) % Px, (x[1] + dy) % Py, x[2] + dt), -1) for i, x in enumerate(X.tolist())}
    cm = np.full(len(keys), -1)
    for j, (d, o) in enumerate(keys):
        if not d: continue
        t_ = tuple(sorted(dm[x] for x in d))
        if -1 in t_: continue
        cand = [k for k in dkey.get(t_, []) if np.isclose(q[k], q[j])]
        if len(cand) == 1: cm[j] = cand[0]
    return cm
maps = []
for dx in range(int(Px)):
    for dy in range(int(Py)):
        m = colmap(dx, dy, 0)
        if (m >= 0).mean() > 0.95: maps.append(((dx, dy), m))
print('spatial symmetries', len(maps), flush=True)
tmaps = [colmap(0, 0, dt) for dt in range(-int(Ts[-1]), int(Ts[-1]) + 1) if dt != 0]
lib = set()
for z in base:
    for zz in [z] + [tuple(sorted(m[list(z)])) for m in tmaps if (m[list(z)] >= 0).all()]:
        for _, m in maps:
            img = tuple(sorted(m[list(zz)].tolist()))
            if -1 in img: continue
            if undet_logical(img): lib.add(img)
print(f'library after translations: {len(lib)} (from {len(base)} base)', flush=True)
pickle.dump(dict(circuit=a.circuit, base=sorted(base), lib=sorted(lib)), open(a.out, 'wb'))
