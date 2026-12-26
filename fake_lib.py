"""Control libraries with the same number of routes and (as far as possible) the same length histogram as the frozen v1 library.
 uniform : random faults;  degree : fault-occurrence counts preserved (random re-deal);  local : random connected fault sets grown from a fault
 of the matching real route (neighbours share a detector);  trivial : undetectable, logically trivial loops z1^z2 (same class, overlapping).
Reports catch at 1/2/5% on final-evaluation shots, and the best-route overlap w(z*&e)/w(z*) for failures vs successes. usage: fake_lib.py CELL [KIND ...]"""
import sys, os, pickle, collections, numpy as np, scipy.sparse as sp
from lib_study import cell, lg, rank, caught, OWN
c = sys.argv[1]; D = cell(c); H, L, w = D['H'], D['L'], D['w']; n = H.shape[1]; F = D['fail'].sum()
Z = [tuple(z) for z in pickle.load(open(OWN[c] + '.pkl', 'rb'))['lib']]; lens = np.array([len(z) for z in Z])
ZT = [tuple(z) for z in pickle.load(open('lib72_union.pkl', 'rb'))['lib']] if c.startswith('72') else Z   # source routes for trivial loops
Hc, Hr = sp.csc_matrix(H), sp.csr_matrix(H); XS = (.01, .02, .05)
def uniform(r): return [tuple(sorted(r.choice(n, l, replace=False).tolist())) for l in lens]
def degree(r):
    a = np.concatenate([np.array(z) for z in Z]); r.shuffle(a); cut = np.cumsum(lens)[:-1]; out = [list(x) for x in np.split(a, cut)]
    for _ in range(200):   # repair duplicates inside a set by swapping with random positions
        bad = [i for i, x in enumerate(out) if len(set(x)) < len(x)]
        if not bad: break
        for i in bad:
            x = out[i]; j = next((k for k in range(len(x)) if x[k] in x[:k]), None)
            if j is None: continue   # already repaired by an earlier swap
            m = r.integers(len(out)); k = r.integers(len(out[m])); x[j], out[m][k] = out[m][k], x[j]
    return [tuple(sorted(set(map(int, x)))) for x in out]
def local(r):
    out = []
    for z in Z:
        s = [int(z[r.integers(len(z))])]
        while len(s) < len(z):
            j = s[r.integers(len(s))]; ds = Hc.indices[Hc.indptr[j]:Hc.indptr[j + 1]]
            if not len(ds): s = [int(z[r.integers(len(z))])]; continue
            d = ds[r.integers(len(ds))]; nb = Hr.indices[Hr.indptr[d]:Hr.indptr[d + 1]]; k = int(nb[r.integers(len(nb))])
            if k not in s: s.append(k)
        out.append(tuple(sorted(s)))
    return out
def trivial(r):
    Z = ZT; M = sp.csr_matrix((np.ones(sum(map(len, Z)), np.int32), np.concatenate([np.array(z) for z in Z]), np.cumsum([0] + [len(z) for z in Z])), shape=(len(Z), n)); LZ = [x.tobytes() for x in np.asarray((M @ sp.csr_matrix(L).T.astype(np.int32)).todense() % 2, np.uint8)]; idx = collections.defaultdict(list)
    for i, z in enumerate(Z):
        for j in z: idx[(j, LZ[i])].append(i)
    pool = collections.defaultdict(set); tries = 0; need = collections.Counter(lens.tolist())
    while tries < 60 * len(Z):
        tries += 1; i = r.integers(len(Z)); j = Z[i][r.integers(len(Z[i]))]; b = idx[(j, LZ[i])]; k = b[r.integers(len(b))]
        if k != i: t = tuple(sorted(set(Z[i]) ^ set(Z[k]))); pool[len(t)].add(t) if t else None
    out = []
    for l, m in sorted(need.items()):
        p = sorted(pool.get(l, ())); out += [p[q] for q in r.permutation(len(p))[:m]]
    rest = [t for l in sorted(pool) for t in sorted(pool[l])]; have = set(out)   # fill up with the shortest unused loops
    for t in rest:
        if len(out) >= len(lens): break
        if t not in have: out.append(t)
    T = [t for t in out]; assert all(not (np.asarray(Hc[:, list(t)].sum(1)).ravel() % 2).any() for t in T[:300]); return T
os.makedirs('logs/fake_lib', exist_ok=True); KINDS = sys.argv[2:] or ['uniform', 'degree', 'local', 'trivial']; tag = c + ('_' + '_'.join(sys.argv[2:]) if sys.argv[2:] else ''); f = open(f'logs/fake_lib/{tag}.txt', 'w'); store = {}
def p(*x): print(*x, flush=True); print(*x, file=f, flush=True)
fi = np.nonzero(D['fail'])[0]; W = np.random.default_rng(1).poisson(1, (1000, len(fi))); Wf = W.sum(1)   # bootstrap over failures
def catch(rk): return {x: caught(D, rk, x) for x in XS}
LGr, arg, _ = lg(D, Z); real = catch(rank(D, LGr)); wt = catch(rank(D, -D['wb']))
def ov(LG, arg, T): wz = np.array([w[list(z)].sum() for z in T]); return (1 - LG / wz[arg]) / 2
def describe(name, LG, arg, T):
    o = ov(LG, arg, T); q = lambda m: '/'.join(f'{v:.2f}' for v in np.quantile(o[m], [.1, .5, .9])); store[name] = o
    a = rank(D, LG); r_f = a[D['fail']].mean() / D['N']
    p(f'    overlap 10/50/90%: failures {q(D["fail"])}  successes {q(~D["fail"])}   AUC {1 - r_f:.3f}   LG<0: {(LG < -1e-9).sum()} shots, {(D["fail"] & (LG < -1e-9)).sum()} fails')
p(f'=== {c}: N={D["N"]} fails={F}; {len(Z)} routes, mean length {lens.mean():.1f}')
p('real library   ' + '  '.join(f'{x:.0%}: {real[x].sum()/F:6.1%}' for x in XS)); describe('real', LGr, arg, Z)
p('weight only    ' + '  '.join(f'{x:.0%}: {wt[x].sum()/F:6.1%}' for x in XS))
for name, fn in (('uniform', uniform), ('degree', degree), ('local', local), ('trivial', trivial)):
    if name not in KINDS: continue
    for s in range(3 if name != 'trivial' else 2):
        T = fn(np.random.default_rng(100 + s)); LG, ar, _ = lg(D, T); k = catch(rank(D, LG)); t = f'{name:8s} seed{s}  '
        for x in XS:
            b = (W @ (real[x][fi].astype(int) - k[x][fi].astype(int))) / Wf * 100; lo, hi = np.quantile(b, [.025, .975]); t += f'{x:.0%}: {k[x].sum()/F:6.1%} (real-fake [{lo:+.0f},{hi:+.0f}])  '
        p(t + f'| {len(T)} sets, mean length {np.mean([len(z) for z in T]):.1f}')
        if s == 0: describe(name, LG, ar, T)
pickle.dump(dict(fail=D['fail'], overlap=store, LG=LGr), open(f'logs/fake_lib/{tag}.pkl', 'wb'))
