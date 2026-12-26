"""Data-free library: no decoder failures used. For every time window [t0, t0+T-1] of the memory-basis sector problem
(exact for these circuits), enumerate ALL undetectable logical fault sets of size <= K with tropidist (complete for
K <= min(d+3, 2d-1)), closed under the window's lattice translations; map to full-DEM columns of the target circuit file."""
import sys, os, time, pickle, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'third_party', 'tropidist'))
from cdist import problem as P, lift, symmetry
import stim
from dem import dem_matrices
ap = argparse.ArgumentParser(); ap.add_argument('--src'); ap.add_argument('--circuit'); ap.add_argument('--T', type=int, default=1)
ap.add_argument('--K', type=int, default=12); ap.add_argument('--out'); a = ap.parse_args()
p = P.load_dem_problem(a.src); q = P.sector_problem(p); assert P.sector_is_exact(p, q)
rows = q.notes['sector_rows']; bits = lambda x: tuple(i for i in range(x.bit_length()) if (x >> i) & 1)
H, L, qq, keys = dem_matrices(stim.Circuit.from_file(a.circuit), return_keys=True); kidx = {k: j for j, k in enumerate(keys)}
def to_full(W, cols):   # window column -> sector column -> full-DEM key -> our column
    out = []
    for c in cols:
        j = W.col_meta[c]; sh = q.h[j]; dets = tuple(sorted(rows[r] for r in bits(sh)))
        out.append(kidx[(dets, bits(q.l[j]))])
    return tuple(sorted(out))
tmax = max(m[2] for m in q.row_meta); lib = {}; t0all = time.time()
for t0 in range(0, int(tmax) - a.T + 2):
    W = P.window_problem(q, t0, t0 + a.T - 1); sym = symmetry.translations(W)
    kw = dict(rank=sym['rank'], anchors=sym['anchors'], colmaps=sym['colmaps']) if sym.get('ok') else {}
    t = time.time(); sols, st = lift.enumerate_solutions(W, a.K, k_table=2, **kw)
    for s in sols: lib[to_full(W, s)] = len(s)
    print(f't0={t0}: window cols {W.ncols}, {len(sols)} sols, {time.time()-t:.1f}s, total {len(lib)}', flush=True)
print(f'# done {time.time()-t0all:.0f}s, |lib|={len(lib)}')
pickle.dump(dict(circuit=a.circuit, lib=sorted(lib), T=a.T, K=a.K), open(a.out, 'wb'))
