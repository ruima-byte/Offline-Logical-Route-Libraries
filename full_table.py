"""One uniform table of all post-selection comparisons: catch (%) at 2x failures / 1% / 5% abort and paired-bootstrap verdict of the library gap against each score.
usage: full_table.py KEY -> logs/full_table/KEY.json"""
import sys, json, pickle, numpy as np, stim, lgq
from overlap_eval import rk
from dem import dem_matrices
k = sys.argv[1]
SH = {'S': ('logs/confirm/S_shots.pkl', 'lib72_relay_learned.pkl'), 'U': ('logs/confirm/U_shots.pkl', 'logs/uniform/lib72.pkl'), 'hgp_lsd': ('logs/hgp/test_lsd.pkl', 'logs/hgp/lib_lsd_all.pkl'), 'hgp_relay': ('logs/hgp/test_relay.pkl', 'logs/hgp/lib_relay_all.pkl'),
      'hgp_transfer': ('logs/hgp/confirm_relay.pkl', 'logs/hgp/lib_lsd_1264.pkl'), 'hgp_transfer_own': ('logs/hgp/confirm_relay.pkl', 'logs/hgp/lib_relay_all.pkl'), 'bb144u': ('logs/uniform/144_p003.pkl', 'logs/uniform/lib144_main320k.pkl')}
def rel(C, H, L): co = C.get_detector_coordinates(); return (H[np.array([co[i][3] >= 3 if len(co[i]) > 3 else True for i in range(C.num_detectors)])].any(0) | L.any(0))
if k in SH:
    fn, lib = SH[k]; d = pickle.load(open(fn, 'rb')); C = stim.Circuit.from_file(d['circuit']); H, L, q = dem_matrices(C); w = np.log((1 - q) / q); ok = d['ok']; e = np.cumsum(d['len']); f = d['fail'][ok]; it = d['iters'][ok].astype(float)
    sm = lambda v: (lambda c0: (c0[e] - c0[e - d['len']])[ok])(np.concatenate([[0], np.cumsum(v[d['flat']])])); wb = sm(w); r = rel(C, H, L) if k == 'S' else None; zw = sm(w * r) if r is not None else None
    sup = [d['flat'][b - n:b].astype(np.int32) for b, n, o in zip(e, d['len'], ok) if o]; Z = [tuple(z) for z in pickle.load(open(lib, 'rb'))['lib']]; LG = lgq.batch(lgq.build(Z, w, H.shape[1]), sup, reps=1)[0]; ex = {}
elif k.startswith('win_'):
    from window import long_circuit, model
    d = pickle.load(open(f'logs/window/{k[4:]}.pkl', 'rb')); C = long_circuit(d['R']); K, q, X = model(C); w = np.log((1 - q) / q); co = C.get_detector_coordinates(); r = np.array([any(co[i][3] >= 3 for i in a[0]) or len(a[1]) > 0 for a in K]); R = [x for x in d['res'] if x[1]]
    f = np.array([x[2] for x in R]); wb = np.array([w[x[0]].sum() for x in R]); zw = np.array([w[x[0]][r[x[0]]].sum() for x in R]); it = np.array([x[3] for x in R], float).sum(1); Z = [tuple(z) for z in pickle.load(open(f'logs/window/lib24_{k[4:]}.pkl', 'rb'))['lib']]; LG = lgq.batch(lgq.build(Z, w, len(K)), [x[0] for x in R], reps=1)[0]; ex = {}
else:
    from lib_study import cell, lg, OWN
    D = cell(k); C = stim.Circuit.from_file(pickle.load(open(f'logs/final/{k}.pkl', 'rb'))['args']['circuit']); r = rel(C, D['H'], D['L']); w, f, wb = D['w'], D['fail'], D['wb']; zw = np.array([w[s][r[s]].sum() for s in D['sups']]); Z = pickle.load(open(OWN[k] + '.pkl', 'rb'))['lib']; LG = lg(D, Z)[0]
    it = np.array([x.get('iters', 0) for x in D['R']], float); ex = {n: -np.array([x[a] for x in D['R']], float) for n, a in (('hamming', 'dH'), ('cluster', 'cl')) if a in D['R'][0]} if 'lsd' in k else {}
N, F = len(f), int(f.sum()); S = {'gap': rk(LG, wb), 'weight': rk(-wb, wb)}
if zw is not None: S['restricted'] = rk(-zw, zw)
if it.any() and 'lsd' not in k: S['iterations'] = rk(-it, wb); S['union'] = rk(np.minimum(S['gap'], S['iterations']).astype(float), wb)
for n, v in ex.items(): S[n] = rk(v, wb)
B = [2 * F, round(.01 * N), round(.05 * N)]; fi = np.nonzero(f)[0]; W = np.random.default_rng(1).multinomial(F, [1 / F] * F, 10000); A = {n: np.array([x[fi] < b for b in B]).T.astype(int) for n, x in S.items()}; out = dict(key=k, N=N, F=F, routes=len(Z), rows={})
for n, a in A.items():
    lo, hi = np.quantile(W @ (A['gap'] - a) / F * 100, [.025, .975], 0); out['rows'][n] = dict(catch=[round(100 * v, 1) for v in a.mean(0)], ci=[[round(x, 1), round(y, 1)] for x, y in zip(lo, hi)], verdict=['better' if x > 0 else 'worse' if y < 0 else 'tie' for x, y in zip(lo, hi)])
json.dump(out, open(f'logs/full_table/{k}.json', 'w')); print(k, N, F, len(Z), {n: (v['catch'], v['verdict'], v['ci'][1]) for n, v in out['rows'].items()}, flush=True)
