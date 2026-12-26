"""Does translation symmetry make libraries small?  Toric code versus unrotated planar code, identical local circuit and noise (stim's unrotated schedule), d = L rounds.
Z-type detectors only -> graph; minimum-weight matching is exact for the base decoder. Closure: all space translations (toric) or all shifts that stay on the
patch (planar), plus time shifts. Exact gap: on the planar code by matching (observable = extra node); the torus the parity constraint
is not a matching problem, so there we report catch only and compare how it saturates with the number of routes.
usage: toric.py {toric|planar} D [--p .004] [--shots 200000] [--train 60000]"""
import argparse, os, time, pickle, numpy as np, stim, pymatching, scipy.sparse as sp, heapq, lgq
a = argparse.ArgumentParser(); a.add_argument('kind'); a.add_argument('d', type=int); a.add_argument('--p', type=float, default=.004); a.add_argument('--shots', type=int, default=200000)
a.add_argument('--train', type=int, default=60000); a.add_argument('--maxlib', type=int, default=150000); a = a.parse_args(); d, tor = a.d, a.kind == 'toric'; S = 2 * d if tor else 2 * d - 1
def circuit(p):
    q = {(x, y): i for i, (x, y) in enumerate((x, y) for x in range(S) for y in range(S))}; data = [c for c in q if (c[0] + c[1]) % 2 == 0]; Zc = [c for c in q if c[0] % 2 == 0 and c[1] % 2 == 1]; Xc = [c for c in q if c[0] % 2 == 1 and c[1] % 2 == 0]
    nb = lambda c, v: ((c[0] + v[0]) % S, (c[1] + v[1]) % S) if tor else (c[0] + v[0], c[1] + v[1]); od = [(1, 0), (0, 1), (0, -1), (-1, 0)]; I = lambda l: [q[c] for c in l]; anc = Xc + Zc
    c = stim.Circuit()
    for k, i in q.items(): c.append('QUBIT_COORDS', [i], k)
    c.append('R', I(data)); c.append('X_ERROR', I(data), p); c.append('R', I(anc)); c.append('X_ERROR', I(anc), p); nz, nm = len(Zc), len(anc)
    for r in range(d):
        c.append('DEPOLARIZE1', I(data), p); c.append('H', I(Xc)); c.append('DEPOLARIZE1', I(Xc), p)
        for v in od:
            pr = [t for z in Zc if nb(z, v) in q for t in (q[nb(z, v)], q[z])] + [t for x in Xc if nb(x, v) in q for t in (q[x], q[nb(x, v)])]; c.append('CX', pr); c.append('DEPOLARIZE2', pr, p)
        c.append('H', I(Xc)); c.append('DEPOLARIZE1', I(Xc), p); c.append('X_ERROR', I(anc), p); c.append('MR', I(anc)); c.append('X_ERROR', I(anc), p)
        for j, z in enumerate(Zc): c.append('DETECTOR', [stim.target_rec(-nz + j)] + ([stim.target_rec(-nz - nm + j)] if r else []), (*z, r))
    c.append('X_ERROR', I(data), p); c.append('M', I(data)); n = len(data); m = {x: stim.target_rec(-n + j) for j, x in enumerate(data)}
    for j, z in enumerate(Zc): c.append('DETECTOR', [m[nb(z, v)] for v in od if nb(z, v) in m] + [stim.target_rec(-n - nz + j)], (*z, d))
    # logical Z = data line commuting with X checks: row y=0 / column x=0 line of the matching parity
    obs = [[(x, 0) for x in range(0, S, 2)], [(1, y) for y in range(1, S, 2)]] if tor else [[(x, 0) for x in range(0, S, 2)]]
    for i, o in enumerate(obs): c.append('OBSERVABLE_INCLUDE', [m[x] for x in o], i)
    return c
def model(p):
    c = circuit(p); co = c.get_detector_coordinates(); X = [tuple(int(v) for v in co[i]) for i in range(c.num_detectors)]; P = {}
    for ins in c.detector_error_model(decompose_errors=False).flattened():
        if ins.type != 'error': continue
        u = ins.args_copy()[0]; D = tuple(sorted(t.val for t in ins.targets_copy() if t.is_relative_detector_id())); o = 0
        for t in ins.targets_copy():
            if t.is_logical_observable_id(): o ^= 1 << t.val
        k = (D, o); P[k] = P.get(k, 0) * (1 - u) + u * (1 - P.get(k, 0))
    P.pop(((), 0), None); return c, X, P
t0 = time.time(); c, X, P = model(a.p); keys = sorted(P); kid = {k: j for j, k in enumerate(keys)}; n, m = len(keys), len(X); assert all(len(k[0]) <= 2 for k in keys), 'not a graph'; assert all(len(k[0]) for k in keys), 'undetectable single-fault logical'
w = lambda P: np.log((1 - np.array([P[k] for k in keys])) / np.array([P[k] for k in keys])); W1 = w(P); _, _, P2 = model(2 * a.p); assert set(P2) == set(P); W2 = w(P2); O = np.array([k[1] for k in keys])
Hs = sp.csc_matrix((np.ones(sum(len(k[0]) for k in keys), np.uint8), ([v for k in keys for v in k[0]], [j for j, k in enumerate(keys) for _ in k[0]])), shape=(m, n)); M1, M2 = (pymatching.Matching(Hs, weights=x) for x in (W1, W2))
ends = [(k[0] + (m,))[:2] for k in keys]; act = lambda E: np.stack([(E[:, np.nonzero(O >> b & 1)[0]].sum(1) % 2) for b in range(2)], 1)
def core(r):   # lightest non-trivial cycle inside the residual (boundary = node m): Dijkstra on (node, homology class)
    adj = {}
    for j in r: u, v = ends[j]; adj.setdefault(u, []).append((v, j)); adj.setdefault(v, []).append((u, j))
    best = (1e18, None)
    for s in ([m] if m in adj else sorted({ends[j][0] for j in r if O[j]})):
        dist, prv, h = {(s, 0): 0.}, {}, [(0., s, 0)]
        while h:
            x, u, l = heapq.heappop(h)
            if x > dist[(u, l)] or x >= best[0]: continue
            if u == s and l:
                z, k = [], (u, l)
                while k != (s, 0): k, j = prv[k]; z.append(j)
                if len(set(z)) == len(z): best = (x, tuple(sorted(z)))
                break
            for v, j in adj[u]:
                k = (v, l ^ int(O[j])); y = x + W1[j]
                if y < dist.get(k, 1e18): dist[k] = y; prv[k] = ((u, l), j); heapq.heappush(h, (y, *k))
    return best[1]
rng = np.random.default_rng(100); q2 = np.array([P2[k] for k in keys]); cores = []; nf = 0
for _ in range(a.train // 5000):
    E = (rng.random((5000, n)) < q2).astype(np.uint8); e = M2.decode_batch(np.asarray((Hs.astype(np.int32) @ E.T.astype(np.int32)).T % 2, np.uint8)); bad = np.nonzero((act(E ^ e) != 0).any(1))[0]; nf += len(bad)
    for i in bad:
        z = core(np.nonzero(E[i] ^ e[i])[0])
        if z: cores.append(z)
    if len(cores) >= 3000: break
cores = cores[:3000]; pos = {x: i for i, x in enumerate(X)}; maps = []; dk = {k[0]: [] for k in keys}
for k in keys: dk[k[0]].append(k)
R = range(0, S, 2) if tor else range(-S + 1, S, 2)
for dx in R:
    for dy in (R if tor else range(-S + 1, S, 2)):
        for dt in range(-d, d + 1):
            f = [pos.get((((x + dx) % S, (y + dy) % S) if tor else (x + dx, y + dy)) + (t + dt,), -1) for x, y, t in X]; cm = np.full(n, -1)
            for j, k in enumerate(keys):
                D = tuple(sorted(f[v] for v in k[0]))
                if D[0] >= 0 and len(dk.get(D, ())) == 1: cm[j] = kid[dk[D][0]]     # observable may change under translation; checked per route
            if (cm >= 0).any(): maps.append(cm)
MP = np.array(maps)
def closure(base):
    out = set()
    for z in set(base):
        im = MP[:, list(z)]; im = np.sort(im[(im >= 0).all(1)], 1)
        for y in map(tuple, np.unique(im, axis=0).tolist()):
            if y in out or len(set(y)) < len(y): continue
            o = 0
            for j in y: o ^= int(O[j])
            if o and not (np.bincount(np.concatenate([keys[j][0] for j in y]), minlength=m) % 2).any(): out.add(y)
        if len(out) > a.maxlib: return None
    return sorted(out)
os.makedirs('logs/toric', exist_ok=True); fo = open(f'logs/toric/{a.kind}_d{d}.txt', 'w')
def pr(*x): print(*x, flush=True); print(*x, file=fo, flush=True)
D, T = c.compile_detector_sampler(seed=8200 + d).sample(a.shots, separate_observables=True); e = np.concatenate([M1.decode_batch(D[k:k + 20000].astype(np.uint8)) for k in range(0, a.shots, 20000)]); fail = (act(e)[:, :T.shape[1]] != T).any(1); F, N = fail.sum(), len(fail)
rr, cc = np.nonzero(e); sup = np.split(cc.astype(np.int32), np.cumsum(np.bincount(rr, minlength=N))[:-1]); wb = np.array([W1[s].sum() for s in sup]); fi = np.nonzero(fail)[0]; bs = np.random.default_rng(1).integers(F, size=(1000, F))
def catch(s):
    o = np.empty(N, int); o[np.lexsort((-wb, s))] = np.arange(N); r = []
    for x in (.01, .05): v = o[fi] < round(x * N); lo, hi = np.quantile(v[bs].mean(1), [.025, .975]); r.append(f'{x:.0%}: {v.mean():.1%} [{lo:.0%},{hi:.0%}]')
    return '  '.join(r)
pr(f'=== {a.kind} d={d} p={a.p}: qubits {S*S}, columns {n}, detectors {m}; test N={N} fails={F} ({F/N:.3%}); training fails {nf} at 2p, {len(cores)} cores ({len(set(cores))} distinct, length median {np.median([len(z) for z in cores]):.0f}); {len(maps)} shifts; {time.time()-t0:.0f}s'); pr('weight  ', catch(-wb))
if not tor:
    HX = sp.vstack([Hs, sp.csr_matrix((O > 0).astype(np.uint8)[None])]).tocsc(); MX = pymatching.Matching(HX, weights=W1); g = []
    for k in range(0, N, 20000):
        s = np.concatenate([D[k:k + 20000].astype(np.uint8), 1 - act(e[k:k + 20000])[:, :1].astype(np.uint8)], 1); g.append(MX.decode_batch(s, return_weights=True)[1])
    gap = np.concatenate(g) - wb; pr('exact   ', catch(gap))
for k in (3, 10, 30, 100, 300, 1000, 3000):
    if k > len(cores): break
    Z = closure(cores[:k])
    if Z is None: pr(f'k={k}: more than {a.maxlib} routes'); break
    LG, _, t = lgq.batch(lgq.build(Z, W1, n), sup, reps=1); x = ''
    if not tor: lo = gap < np.quantile(gap, .01); assert (LG > gap - 1e-2).all(); x = f' | LG=gap: riskiest 1% {(abs(LG-gap)<1e-2)[lo].mean():.0%}, fails {(abs(LG-gap)<1e-2)[fail].mean():.0%}'
    pr(f'k={k:4d} ({len(set(cores[:k]))} distinct) routes {len(Z):6d}  {catch(LG)}  {t.mean()/1e3:.1f} us{x}')
pr(f'{time.time()-t0:.0f}s')
