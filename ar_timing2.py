"""Clean timing (one core, machine otherwise idle) for the frozen final cells, BP-LSD or Relay-BP.
Strata by library-gap rank: top 5% (gate), 5-10% (ring), rest; n shots from each, re-sampled from the cell's own seeds (seed0 + chunk).
Per shot: base decode time, AR extra time at b_f (two reweighted decodes), library-gap query time (C kernel, best of reps).
Cost of 'AR on gate g' vs 'AR on every shot' = g*t_AR(gate) / [sum_strata frac*t_AR(stratum)]."""
import time, argparse, pickle, numpy as np, stim, scipy.sparse as sp
from dem import dem_matrices
import lgq
ap = argparse.ArgumentParser(); ap.add_argument('cell'); ap.add_argument('--lib'); ap.add_argument('--n', type=int, default=100)
ap.add_argument('--bf', type=float, default=1.1); ap.add_argument('--out'); a = ap.parse_args()
C = pickle.load(open(a.cell, 'rb')); A = C['args']; R = C['res']; N = len(R); ch = A['chunk']; DEC = A['dec']; seed0 = A.get('seed0', 1000)
c = stim.Circuit.from_file(A['circuit']); H, L, q = dem_matrices(c); w = np.log((1 - q) / q)
I = lgq.build(pickle.load(open(a.lib, 'rb'))['lib'], w, H.shape[1]); sups = [np.asarray(r['sup'], np.int32) for r in R]
LG, _, _ = lgq.batch(I, sups, reps=1)
wb = np.array([r['wb'] for r in R]); order = np.lexsort((-wb, LG))
k5, k10 = int(round(.05 * N)), int(round(.10 * N)); rng = np.random.default_rng(11)
strata = {'gate 0-5%': (order[:k5], .05), 'ring 5-10%': (order[k5:k10], .05), 'rest': (order[k10:], .90)}
pick = {s: rng.choice(ix, a.n, replace=False) for s, (ix, _) in strata.items()}
Hc = sp.csr_matrix(H)
if DEC == 'lsd':
    from ldpc import BpLsdDecoder
    d = BpLsdDecoder(Hc, error_channel=list(q), max_iter=30, bp_method='minimum_sum', ms_scaling_factor=0.625, schedule='parallel', lsd_method='lsd_cs', lsd_order=0)
    def dec(s, p, base=False): d.update_channel_probs(list(p)); return d.decode(s)
else:
    import relay_bp
    H8 = sp.csr_matrix(H, dtype=np.uint8)
    mk = lambda p: relay_bp.RelayDecoderF32(H8, error_priors=np.asarray(p, np.float64), gamma0=0.1, pre_iter=80, num_sets=300, set_max_iter=60,
                                            gamma_dist_interval=(-0.24, 0.66), stop_nconv=5)
    d0 = mk(q)
    def dec(s, p, base=False): return np.asarray((d0 if base else mk(p)).decode_detailed(s).decoding, np.uint8)
allp = np.concatenate(list(pick.values())); shots = {}
for k in sorted(set(allp // ch)):
    D, _ = c.compile_detector_sampler(seed=seed0 + k).sample(ch, separate_observables=True)
    for i in allp[allp // ch == k]: assert D[i - k * ch].sum() == R[i]['ndet']; shots[int(i)] = D[i - k * ch].astype(np.uint8)
_, _, tq = lgq.batch(I, sups, reps=5)   # per-shot LG query ns over the WHOLE cell, last of 5 passes (warm)
T = {}
for s, ix in pick.items():
    for i in ix:
        sh = shots[int(i)]; t = time.perf_counter(); e0 = dec(sh, q, True); tb = time.perf_counter() - t
        t = time.perf_counter(); p1 = q.copy(); m = e0 == 1; p1[m] = p1[m] ** a.bf; e1 = dec(sh, p1)
        p2 = p1.copy(); m = e1 == 1; p2[m] = p2[m] ** a.bf; dec(sh, p2); ta = time.perf_counter() - t
        T[int(i)] = (s, tb, ta)
def m(s, j): return np.mean([v[j] for v in T.values() if v[0] == s])
tb_all = sum(f * m(s, 1) for s, (_, f) in strata.items()); ta_all = sum(f * m(s, 2) for s, (_, f) in strata.items())
ta_g5 = .05 * m('gate 0-5%', 2); ta_g10 = ta_g5 + .05 * m('ring 5-10%', 2)
print(f'# {a.cell} [{DEC}] n={a.n}/stratum, b_f={a.bf}, one core, idle VM')
for s in strata: print(f'  {s:11s}: base {m(s,1)*1e3:8.1f} ms   AR extra {m(s,2)*1e3:8.1f} ms')
print(f'  library-gap query: mean {tq.mean()/1e3:.2f} µs, p99 {np.quantile(tq,.99)/1e3:.2f} µs, max {tq.max()/1e3:.1f} µs (all {N} shots)')
print(f'  per-shot averages: base {tb_all*1e3:.1f} ms; AR on all {ta_all*1e3:.1f} ms; AR on gate 5% {ta_g5*1e3:.1f} ms; gate 10% {ta_g10*1e3:.1f} ms')
print(f'  AR-on-gate cost / AR-on-all: 5% -> {ta_g5/ta_all*100:.1f}%, 10% -> {ta_g10/ta_all*100:.1f}%')
print(f'  total pipeline per shot (base + LG + AR): AR on all {(tb_all+ta_all)*1e3:.1f} ms; cascade 5% {(tb_all+tq.mean()/1e9+ta_g5)*1e3:.1f} ms '
      f'-> {(tb_all+ta_all)/(tb_all+tq.mean()/1e9+ta_g5):.2f}x faster')
pickle.dump(dict(cell=a.cell, T=T, tq=tq, strata={s: f for s, (_, f) in strata.items()}), open(a.out, 'wb'))
