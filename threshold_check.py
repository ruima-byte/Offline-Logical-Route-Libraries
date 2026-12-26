"""Fixed-threshold checks. 'transfer': calibrate (tau_LG, tau_w) on the BB72 SI1000 first set, apply to the 400,000-shot test set.
'window': strict LG < tau in sliding windows. usage: threshold_check.py transfer | window lsd|relay"""
import sys, pickle, numpy as np, stim, lgq
if sys.argv[1] == 'transfer':
    from lib_study import cell
    from dem import dem_matrices
    D = cell('72_x1_relay'); w = D['w']; Z = [tuple(z) for z in pickle.load(open('lib72_relay_learned.pkl', 'rb'))['lib']]; I = lgq.build(Z, w, D['H'].shape[1])
    a, wa = lgq.batch(I, D['sups'], reps=1)[0], D['wb']; d = pickle.load(open('logs/confirm/S_shots.pkl', 'rb')); assert d['ok'].all()
    e = np.cumsum(d['len']); sup = [d['flat'][b - n:b].astype(np.int32) for b, n in zip(e, d['len'])]; b = lgq.batch(I, sup, reps=1)[0]; wb = np.array([w[s].sum() for s in sup]); f = d['fail']
    N, F = len(a), int(D['fail'].sum()); a, b, wa, wb = (np.round(x, 9) for x in (a, b, wa, wb)); o = np.lexsort((-wa, a)); print(f'calibration {N} shots {F} failures; test {len(b)} shots {f.sum()} failures')
    for n in (2 * F, round(.01 * N), round(.05 * N)):
        t, u = a[o[n - 1]], wa[o[n - 1]]; h = (b < t) | ((b == t) & (wb >= u)); g = b <= t
        print(f'target {n / N:.3%}: discard {h.mean():.3%} catch {h[f].mean():.1%} | LG<=tau only: discard {g.mean():.3%} catch {g[f].mean():.1%}')
else:
    from window import long_circuit, model, windows
    k = sys.argv[2]; d = pickle.load(open(f'logs/window/{k}.pkl', 'rb')); K, q, X = model(long_circuit(d['R'])); w = np.log((1 - q) / q); V = windows(K, X, d['R'], d['W'], d['C']); r = [x for x in d['res'] if x[1]]
    Z = [tuple(z) for z in pickle.load(open(f'logs/window/lib24_{k}.pkl', 'rb'))['lib']]; sup = [x[0] for x in r]; f = np.array([x[2] for x in r]); full = lgq.batch(lgq.build(Z, w, len(K)), sup, reps=1)[0]
    cw = np.zeros(len(K), int)
    for j, (_, com, _) in enumerate(V): cw[com] = j
    zk = np.array([cw[list(z)].max() for z in Z]); Y = [z for z, j in zip(Z, zk) if j < len(V) - 1]
    early = lgq.batch(lgq.build(Y, w, len(K)), [s[cw[s] < len(V) - 1] for s in sup], reps=1)[0]; t = np.sort(full)[2 * f.sum() - 1]
    for n, op in (('LG < tau', lambda v: v < t - 1e-9), ('LG <= tau', lambda v: v <= t + 1e-9)):
        h = op(full); c = h & f; print(f'{k} tau {t:.2f} {n}: flags {h.mean():.2%}, catches {c.sum() / f.sum():.1%}, before the last window {(op(early) & c).sum() / c.sum():.0%}')
