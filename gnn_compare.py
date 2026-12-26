"""Head-to-head with the released graph-neural post-selector on ITS circuits, decoder (BP+LSD-0 run on every shot) and weights; same shots for all scores.
usage: gnn_compare.py run MODEL SHOTS SEED0 PROCS NSUCC  -> logs/gnn/MODEL_SEED0.pkl ;  gnn_compare.py eval MODEL LIB [LIB..] -> logs/gnn/MODEL.txt"""
import sys, os, glob, time, pickle, numpy as np
sys.path[:0] = ['third_party/MPNN4QEC/src', 'third_party/pylib_gnn']
G = {}
def init(m):
    import torch; torch.set_num_threads(1); torch.set_grad_enabled(False)
    from mpnn4qec.inference import Postselector; from mpnn4qec.evaluation import Evaluator
    G['e'] = Evaluator(Postselector(m))
def work(a):   # decode every shot (BP + LSD-0); no GNN
    seed, n = a; E = G['e']; S = E.selector; sy, ob = E.circuit.compile_detector_sampler(seed=seed).sample(n, separate_observables=True); sy = np.ascontiguousarray(sy, np.uint8); out = []
    for k in range(0, n, 100):
        b = sy[k:k + 100]; f, ll = S._bp_features(b, return_llrs=True)
        for i, s in enumerate(b):
            c = E.lsd.decode(s, ll[i]) if s.any() else np.zeros(ll.shape[1], np.uint8); out.append((bool(((E.logical_action @ c) % 2 != ob[k + i]).any()), np.nonzero(c)[0].astype(np.int32)))
    return out
def score(a):  # GNN on selected shots of one block
    seed, n, idx = a; E = G['e']; sy = np.ascontiguousarray(E.circuit.compile_detector_sampler(seed=seed).sample(n, separate_observables=True)[0], np.uint8)[idx]
    return np.concatenate([E.selector._score_batch(sy[k:k + 8], E.selector._bp_features(sy[k:k + 8])) for k in range(0, len(idx), 8)])
def cols(m):
    import stim; from dem import dem_matrices; init(m); E = G['e']; H, L, q, keys = dem_matrices(stim.Circuit.from_file(f'circuits/gnn_{m}_x1.stim'), return_keys=True)
    kid = {k: j for j, k in enumerate(keys)}; M = E.selector.check_matrix.tocsc(); mp = np.array([kid[(tuple(sorted(M.indices[M.indptr[j]:M.indptr[j + 1]].tolist())), tuple(np.nonzero(E.logical_action[:, j])[0].tolist()))] for j in range(M.shape[1])])
    assert np.allclose(q[mp], E.selector.graph['priors']) and len(set(mp)) == len(keys); return mp, np.log((1 - q) / q), len(keys)
if __name__ == '__main__':
    os.makedirs('logs/gnn', exist_ok=True); m = sys.argv[2]
    if sys.argv[1] == 'run':
        from multiprocessing import get_context
        n, s0, pr, ns = map(int, sys.argv[3:7]); t = time.time(); ch = 1000; nb = n // ch
        with get_context('spawn').Pool(pr, initializer=init, initargs=(m,)) as p:
            res = [x for r in p.map(work, [(s0 + i, ch) for i in range(nb)], chunksize=1) for x in r]; f = np.array([x[0] for x in res]); N = len(res); t1 = time.time() - t
            rnd = np.random.default_rng(s0).choice(N, ns, replace=False); sel = np.unique(np.concatenate([np.nonzero(f)[0], rnd])); J = []
            for i in range(nb):
                q = sel[(sel >= i * ch) & (sel < (i + 1) * ch)] - i * ch; J += [(s0 + i, ch, q)] if len(q) else []
            sc = np.concatenate(p.map(score, J, chunksize=1))
        pickle.dump(dict(res=res, sel=sel, rnd=np.sort(rnd), score=sc), open(f'logs/gnn/{m}_{s0}.pkl', 'wb')); print(m, N, 'shots', f.sum(), 'fails; GNN on', len(sel), f'decode {t1:.0f}s total {time.time()-t:.0f}s')
    else:
        import lgq; mp, w, nc = cols(m); P = [pickle.load(open(x, 'rb')) for x in sorted(glob.glob(f'logs/gnn/{m}_[0-9]*.pkl'))]; res, sel, rnd, sc, o0 = [], [], [], [], 0
        for q in P: res += q['res']; sel.append(q['sel'] + o0); rnd.append(q['rnd'] + o0); sc.append(q['score']); o0 += len(q['res'])
        sel, rnd, sc = map(np.concatenate, (sel, rnd, sc)); N = len(res); f = np.array([x[0] for x in res]); F = f.sum(); fi = np.nonzero(f)[0]; g = np.full(N, np.nan); g[sel] = sc; X = (.001, .002, .005, .01, .02, .05, .1)
        sup = [mp[x[1]].astype(np.int32) for x in res]; wb = np.array([w[s].sum() for s in sup]); K = {'solution weight': -wb}; os_ = rnd[~f[rnd]]; r = np.random.default_rng(1); B = 1000
        for l in sys.argv[3:]:
            Z = [tuple(z) for z in pickle.load(open(l, 'rb'))['lib']]; LG, _, t = lgq.batch(lgq.build(Z, w, nc), sup, reps=1); K['library gap ' + os.path.basename(l)[:-4] + f' ({len(Z)} routes, {t.mean()/1e3:.1f} us)'] = LG
        o = open(f'logs/gnn/{m}.txt', 'w')
        def p(*x): print(*x, flush=True); print(*x, file=o, flush=True)
        def cg(ff, ss):   # GNN catch: abort budget counts failures exactly and successes by Horvitz-Thompson from the random stratum
            v = np.concatenate([g[ff], g[ss]]); wt = np.concatenate([np.ones(len(ff)), np.full(len(ss), (N - F) / len(ss))]); u = np.argsort(v, kind='stable'); cw = np.cumsum(wt[u]); isf = np.concatenate([np.ones(len(ff)), np.zeros(len(ss))])[u]; cf = np.cumsum(isf)
            return np.array([(cf[k - 1] if (k := np.searchsorted(cw, x * N, side='right')) else 0) for x in X]) / len(ff)
        W = [r.integers(F, size=F) for _ in range(B)]; g0 = cg(fi, os_); gb = np.array([cg(fi[a], os_[r.integers(len(os_), size=len(os_))]) for a in W])
        p(f'=== {m}: N={N} fails={F} ({F/N:.4%} per shot); GNN scored on all failures + {len(os_)} random successes'); p('abort budget: ' + '  '.join(f'{x:.1%}' for x in X))
        q = np.quantile(gb, [.025, .975], 0) * 100; p('GNN: ' + '  '.join(f'{a:.1%} [{l:.0f},{h:.0f}]' for a, l, h in zip(g0, *q)))
        for n, k in K.items():
            rk = np.empty(N, int); rk[np.lexsort((-wb, k))] = np.arange(N); C = np.array([rk[fi] < round(x * N) for x in X]).T; d = np.quantile(np.array([C[a].mean(0) for a in W]) - gb, [.025, .975], 0) * 100
            p(f'{n}: ' + '  '.join(f'{c:.1%} (minus GNN [{l:+.0f},{h:+.0f}])' for c, l, h in zip(C.mean(0), *d)))
