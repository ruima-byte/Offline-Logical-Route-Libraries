"""Surface code: library gap vs the exact gap. Rotated memory-Z, d rounds, stim uniform circuit noise; Z-type detectors only, so the error model is a
graph and minimum-weight matching is exact. The logical observable becomes an extra node: forcing it to 0/1 gives both class-best weights.
 exact gap  : |w(best, L=0) - w(best, L=1)|  (e_hat = overall best, so anchored gap = class-best gap)
 library    : learned at 2x noise; residual of a failure -> lightest boundary-to-observable path inside it; closed under space/time shifts that
              map columns to columns with the same observable (no torus here, so images falling off the lattice are lost)
usage: surface.py D [--p .004] [--shots 300000] -> logs/surface/d{D}.{txt,pkl}"""
import argparse, os, time, pickle, numpy as np, stim, pymatching, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
import lgq
ap = argparse.ArgumentParser(); ap.add_argument('d', type=int); ap.add_argument('--p', type=float, default=.004); ap.add_argument('--shots', type=int, default=300000)
ap.add_argument('--train', type=int, default=100000); ap.add_argument('--maxlib', type=int, default=400000); a = ap.parse_args(); d = a.d
def model(p):
    c = stim.Circuit.generated('surface_code:rotated_memory_z', distance=d, rounds=d, after_clifford_depolarization=p, before_round_data_depolarization=p,
                               before_measure_flip_probability=p, after_reset_flip_probability=p)
    co = c.get_detector_coordinates(); X = np.array([co[i] for i in range(c.num_detectors)])
    # Z-type detectors = those present in the first time slice (X-type ones are random there)
    first = {tuple(x[:2]) for x in X if x[2] == X[:, 2].min()}; keep = np.array([tuple(x[:2]) in first for x in X]); new = np.cumsum(keep) - 1
    prob = {}
    for inst in c.detector_error_model(decompose_errors=False).flattened():
        if inst.type != 'error': continue
        q = inst.args_copy()[0]; ds, o = [], 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                if keep[t.val]: ds.append(int(new[t.val]))
            elif t.is_logical_observable_id(): o ^= 1
        k = (tuple(sorted(ds)), o)
        if k != ((), 0): prob[k] = prob.get(k, 0) * (1 - q) + q * (1 - prob.get(k, 0))
    return c, X[keep], keep, prob
c, X, keep, P = model(a.p); keys = sorted(P); kid = {k: j for j, k in enumerate(keys)}; n = len(keys); m = len(X); B, LN = m + 1, m   # node LN = observable, B = boundary
assert all(len(k[0]) + k[1] <= 2 for k in keys), 'not graph-like'
q = np.array([P[k] for k in keys]); w = np.log((1 - q) / q)
ends = np.array([(list(k[0]) + ([LN] if k[1] else []) + [B])[:2] for k in keys])
def matching(w):
    H = sp.lil_matrix((m + 1, n), dtype=np.uint8)
    for j, (u, v) in enumerate(ends):
        H[u, j] = 1
        if v != B: H[v, j] = 1
    return pymatching.Matching(H.tocsc(), weights=w)
def decode(M, det):
    s = np.concatenate([det, np.zeros((len(det), 1), np.uint8)], 1); e0, w0 = M.decode_batch(s, return_weights=True); s[:, -1] = 1
    e1, w1 = M.decode_batch(s, return_weights=True); lam = (w1 < w0).astype(int); return np.where(lam[:, None], e1, e0).astype(np.uint8), lam, np.abs(w1 - w0)
# --- learn at 2x noise
_, _, _, P2 = model(2 * a.p); assert set(P2) == set(P); q2 = np.array([P2[k] for k in keys]); w2 = np.log((1 - q2) / q2); M2 = matching(w2)
rng = np.random.default_rng(100); cores = []; nf = 0; Hd = sp.csr_matrix((np.ones(sum(len(k[0]) for k in keys), np.int32), (np.concatenate([k[0] for k in keys]).astype(int),
     np.repeat(np.arange(n), [len(k[0]) for k in keys]))), shape=(m, n)); Lv = np.array([k[1] for k in keys])
t0 = time.time(); tr = 0
while tr < a.train and len(cores) < 10000:
    E = (rng.random((5000, n)) < q2).astype(np.uint8); det = np.asarray((Hd @ E.T).T % 2, np.uint8); eh, lam, _ = decode(M2, det); tr += 5000
    for i in np.nonzero(lam != (E @ Lv) % 2)[0]:
        r = np.nonzero(E[i] ^ eh[i])[0]; nf += 1; best = {}
        for j in r:
            k = tuple(ends[j]);
            if k not in best or w[j] < w[best[k]]: best[k] = j
        u, v = np.array(list(best)).T; g = sp.csr_matrix((w[list(best.values())], (u, v)), shape=(m + 2, m + 2)); _, pr = dijkstra(g, directed=False, indices=B, return_predecessors=True)
        z, x = [], LN
        while x != B: y = pr[x]; z.append(best[(x, y)] if (x, y) in best else best[(y, x)]); x = y
        cores.append(tuple(sorted(map(int, z))))
cores = cores[:10000]
# --- shifts
pos = {tuple(x): i for i, x in enumerate(X.tolist())}; xs = sorted(set(X[:, 0])); ts = sorted(set(X[:, 2])); R = int(xs[-1] - xs[0]); maps = []
for dx in range(-R, R + 1):
    for dy in range(-R, R + 1):
        for dt in range(-int(ts[-1]), int(ts[-1]) + 1):
            f = np.array([pos.get((x[0] + dx, x[1] + dy, x[2] + dt), -1) for x in X.tolist()])
            if (f >= 0).sum() < 1: continue
            cm = np.array([kid.get((tuple(sorted(f[list(k[0])].tolist())), k[1]), -1) if (f[list(k[0])] >= 0).all() else -1 for k in keys]) if (f >= 0).mean() > .05 else None
            if cm is not None: maps.append(cm)
MP = np.array(maps)
def close(base):
    out = set()
    for z in base:
        im = MP[:, list(z)]; out.update(map(tuple, np.sort(im[(im >= 0).all(1)], 1).tolist()))
        if len(out) > a.maxlib: return None
    return sorted(out)
# --- test
os.makedirs('logs/surface', exist_ok=True); fo = open(f'logs/surface/d{d}.txt', 'w')
def p(*x): print(*x, flush=True); print(*x, file=fo, flush=True)
M = matching(w); D, O = c.compile_detector_sampler(seed=8000 + d).sample(a.shots, separate_observables=True); sup, lam, gap = [], [], []
for k in range(0, a.shots, 10000):
    e, l, g = decode(M, D[k:k + 10000][:, keep].astype(np.uint8)); lam.append(l); gap.append(g); r, cc = np.nonzero(e); sup += np.split(cc.astype(np.int32), np.cumsum(np.bincount(r, minlength=len(e)))[:-1])
lam, gap = np.concatenate(lam), np.concatenate(gap); fail = lam != O[:, 0]; N, F = len(fail), fail.sum(); wb = np.array([w[s].sum() for s in sup])
p(f'=== d={d} p={a.p} N={N} fails={F} ({F/N:.3%}); columns {n}; training {tr} shots at {2*a.p}: {nf} fails, {len(cores)} cores ({len(set(cores))} distinct), length median {np.median([len(z) for z in cores]):.0f}; {len(maps)} shifts; {time.time()-t0:.0f}s')
def catch(score, x): o = np.lexsort((-wb, score)); return fail[o[:round(x * N)]].sum() / F
XS = (.001, .01, .05); p('exact gap        catch ' + ' '.join(f'{x:.1%}:{catch(gap, x):6.1%}' for x in XS)); p('solution weight  catch ' + ' '.join(f'{x:.1%}:{catch(-wb, x):6.1%}' for x in XS))
last = None
for k in (10, 30, 100, 300, 1000, 3000, 10000):
    if k > len(cores): break
    Z = close(cores[:k])
    if Z is None: p(f'k={k}: library > {a.maxlib} routes, stopped'); break
    LG, _, tns = lgq.batch(lgq.build(Z, w, n), sup, reps=1); assert (LG >= gap - 1e-3 * np.maximum(1, gap)).all(), (LG - gap).min()
    ex = np.abs(LG - gap) < 1e-2 * np.maximum(1, gap); lo = gap < np.quantile(gap, .01)
    p(f'k={k:4d} routes {len(Z):6d}  catch ' + ' '.join(f'{x:.1%}:{catch(LG, x):6.1%}' for x in XS) + f' | LG=gap: all {ex.mean():.1%}, riskiest 1% {ex[lo].mean():.1%}, fails {ex[fail].mean():.1%} | median LG-gap: all {np.median(LG-gap):.2f}, riskiest 1% {np.median((LG-gap)[lo]):.2f} | query {tns.mean()/1e3:.1f} us')
    last = LG
p('bin        exact: fails/shots       LG: fails/shots      1/(1+e^mid)')
for l, h in ((-1e-9, 1), (1, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 15), (15, 99)):
    A, Bn = (gap >= l) & (gap < h), (last >= l) & (last < h); p(f'[{l:.0f},{h}) {fail[A].sum():6d}/{A.sum():<7d}={fail[A].mean() if A.any() else 0:.4f}  {fail[Bn].sum():6d}/{Bn.sum():<7d}={fail[Bn].mean() if Bn.any() else 0:.4f}   {1/(1+np.exp((l+h)/2)):.4f}')
pickle.dump(dict(gap=gap, LG=last, fail=fail, wb=wb), open(f'logs/surface/d{d}.pkl', 'wb')); p(f'{time.time()-t0:.0f}s')
