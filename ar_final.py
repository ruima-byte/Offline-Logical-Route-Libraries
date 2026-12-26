"""Final (frozen) evaluation AR runs. Strata, all with inclusion probability 1 unless stated:
  fails (all bs) | random fraction f of the rest (all bs, pi=f) | LG gate top-gL | weight gate top-gW | cluster gate top-gW (BP-LSD only)
Gate-only shots run AR at the frozen b only. Seeds of the cell: args.seed0 + chunk index. Same decoders as ar_grid2.py."""
import time, argparse, pickle, numpy as np, stim, scipy.sparse as sp
from multiprocessing import Pool
from dem import dem_matrices
import lgq
ap = argparse.ArgumentParser(); ap.add_argument('cell'); ap.add_argument('--lib'); ap.add_argument('--bf', type=float, required=True)
ap.add_argument('--bs', type=float, nargs='+', default=[1.005, 1.025, 1.1]); ap.add_argument('--gL', type=float, default=0.10)
ap.add_argument('--gW', type=float, default=0.05); ap.add_argument('--frac', type=float, default=0.02); ap.add_argument('--procs', type=int, default=1)
ap.add_argument('--out'); a = ap.parse_args(); G = {}
C = pickle.load(open(a.cell, 'rb')); A = C['args']; R = C['res']; circ = A['circuit']; DEC = A['dec']; seed0 = A.get('seed0', 1000)
def init():
    H, L, q = dem_matrices(stim.Circuit.from_file(circ)); G.update(H=H, L=L, q=q); Hc = sp.csr_matrix(H)
    if DEC == 'lsd':
        from ldpc import BpLsdDecoder
        G['d'] = BpLsdDecoder(Hc, error_channel=list(q), max_iter=30, bp_method='minimum_sum', ms_scaling_factor=0.625,
                              schedule='parallel', lsd_method='lsd_cs', lsd_order=0)
    else:
        import relay_bp
        H8 = sp.csr_matrix(H, dtype=np.uint8)
        G['mk'] = lambda p: relay_bp.RelayDecoderF32(H8, error_priors=np.asarray(p, np.float64), gamma0=0.1, pre_iter=80, num_sets=300,
                                                     set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=5)
        G['d0'] = G['mk'](q)
def dec(s, p, base=False):
    if DEC == 'lsd': G['d'].update_channel_probs(list(p)); e = G['d'].decode(s)
    else: e = np.asarray((G['d0'] if base else G['mk'](p)).decode_detailed(s).decoding, np.uint8)
    return e, bool(((G['H'] @ e) % 2 == s).all())
def work(arg):
    s, bs = arg; s = s.astype(np.uint8); L, q = G['L'], G['q']; t = time.perf_counter()
    e0, ok0 = dec(s, q, base=True); tb = time.perf_counter() - t; l0 = tuple(((L @ e0) % 2).tolist()); acc, tt = {}, {}
    for b in bs:
        t = time.perf_counter()
        p1 = q.copy(); m = e0 == 1; p1[m] = p1[m] ** b; e1, ok1 = dec(s, p1)
        p2 = p1.copy(); m = e1 == 1; p2[m] = p2[m] ** b; e2, ok2 = dec(s, p2); tt[b] = time.perf_counter() - t
        acc[b] = bool(ok0 and ok1 and ok2 and tuple(((L @ e1) % 2).tolist()) == l0 and tuple(((L @ e2) % 2).tolist()) == l0)
    return dict(lam=l0, accept=acc, t_base=tb, t_ar=tt)
if __name__ == '__main__':
    c = stim.Circuit.from_file(circ); N = len(R); ch = A['chunk']; assert N % ch == 0
    H, L, q = dem_matrices(c); w = np.log((1 - q) / q); I = lgq.build(pickle.load(open(a.lib, 'rb'))['lib'], w, H.shape[1])
    LG, _, _ = lgq.batch(I, [np.asarray(r['sup'], np.int32) for r in R], reps=1)
    fail = np.array([r['lam'] != r['true'] for r in R]); wb = np.array([r['wb'] for r in R]); cl = np.array([r.get('cl', np.nan) for r in R], float)
    def top(order, g): m = np.zeros(N, bool); m[order[:int(round(g * N))]] = True; return m
    gl = top(np.lexsort((-wb, LG)), a.gL); gw = top(np.argsort(-wb), a.gW)
    gc = top(np.argsort(-cl), a.gW) if np.isfinite(cl).all() else np.zeros(N, bool)
    rnd = np.random.default_rng(7).random(N) < a.frac
    full = fail | rnd; take = full | gl | gw | gc; sel = np.nonzero(take)[0]
    pi_full = np.where(fail, 1.0, a.frac)   # inclusion prob for the all-b strata (AR-alone estimates)
    jobs = []; t0 = time.time()
    for kk in range(N // ch):
        idx = sel[(sel >= kk * ch) & (sel < (kk + 1) * ch)] - kk * ch
        if len(idx) == 0: continue
        D, _ = c.compile_detector_sampler(seed=seed0 + kk).sample(ch, separate_observables=True)
        for i in idx:
            g = kk * ch + i; assert D[i].sum() == R[g]['ndet'], 'misaligned'
            jobs.append((D[i], list(a.bs) + ([a.bf] if a.bf not in a.bs else []) if full[g] else [a.bf]))
    print(f'{a.cell} [{DEC}] seed0={seed0}: N={N} fails={fail.sum()}; AR shots {len(sel)} (all-b {full.sum()}, LG gate {gl.sum()}, '
          f'W gate {gw.sum()}, C gate {gc.sum()}); bf={a.bf}', flush=True)
    with Pool(a.procs, initializer=init) as pool: res = pool.map(work, jobs, chunksize=2)
    match = np.mean([res[j]['lam'] == tuple(R[i]['lam']) for j, i in enumerate(sel)])
    print(f'base label match {match*100:.2f}%; {time.time()-t0:.0f}s', flush=True)
    pickle.dump(dict(cell=a.cell, lib=a.lib, bf=a.bf, bs=a.bs, gL=a.gL, gW=a.gW, frac=a.frac, sel=sel, full=full[sel], pi_full=pi_full[sel],
                     gl=gl[sel], gw=gw[sel], gc=gc[sel], res=res, match=float(match)), open(a.out, 'wb'))
