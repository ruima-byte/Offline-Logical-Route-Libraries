"""Escalation on the final-evaluation shots: base BP-LSD, flagged shots re-decoded by Relay-BP (Relay output used iff it satisfies the syndrome).
Exploratory (not pre-registered). Relay-BP runs on: all base failures, top 5% of each trigger, random 2% of all shots (HT estimate of 'Relay on all').
usage: escalate_relay.py CELL LIB PROCS   -> logs/escalate_relay/CELL.{pkl,txt};  escalate_relay.py --timing CELL LIB  -> single-core timing"""
import sys, os, time, pickle, numpy as np, stim, scipy.sparse as sp
from multiprocessing import Pool
from dem import dem_matrices
import lgq
G = {}
def init(circ, lsd=False):
    import relay_bp
    H, L, q = dem_matrices(stim.Circuit.from_file(circ)); G.update(H=H, L=L)
    G['r'] = relay_bp.RelayDecoderF32(sp.csr_matrix(H, dtype=np.uint8), error_priors=np.asarray(q, np.float64), gamma0=0.1, pre_iter=80, num_sets=300,
                                      set_max_iter=60, gamma_dist_interval=(-0.24, 0.66), stop_nconv=5)
    if lsd:
        from ldpc import BpLsdDecoder
        G['b'] = BpLsdDecoder(sp.csr_matrix(H), error_channel=list(q), max_iter=30, bp_method='minimum_sum', ms_scaling_factor=0.625,
                              schedule='parallel', lsd_method='lsd_cs', lsd_order=0)
def work(s):
    s = s.astype(np.uint8); t = time.perf_counter(); e = np.asarray(G['r'].decode_detailed(s).decoding, np.uint8); t = time.perf_counter() - t
    return tuple(((G['L'] @ e) % 2).tolist()), bool(((G['H'] @ e) % 2 == s).all()), t
def setup(cell, lib):
    C = pickle.load(open(f'logs/final/{cell}.pkl', 'rb')); A, R = C['args'], C['res']; N = len(R)
    H, L, q = dem_matrices(stim.Circuit.from_file(A['circuit'])); w = np.log((1 - q) / q)
    LG, _, _ = lgq.batch(lgq.build(pickle.load(open(lib, 'rb'))['lib'], w, H.shape[1]), [np.asarray(r['sup'], np.int32) for r in R], reps=1)
    wb, cl, dH = (np.array([r[k] for r in R], float) for k in ('wb', 'cl', 'dH')); rk = {}
    for n, key in (('LG', LG), ('weight', -wb), ('d_H', -dH), ('cluster', -cl)):
        o = np.lexsort((-wb, key)); rk[n] = np.empty(N, int); rk[n][o] = np.arange(N)
    return A, R, N, rk, np.array([r['lam'] != r['true'] for r in R])
def shots(A, R, N, sel):
    c = stim.Circuit.from_file(A['circuit']); ch = A['chunk']; out = []
    for k in range(N // ch):
        idx = sel[(sel >= k * ch) & (sel < (k + 1) * ch)]
        if not len(idx): continue
        D, O = c.compile_detector_sampler(seed=A['seed0'] + k).sample(ch, separate_observables=True)
        for i in idx: assert D[i - k * ch].sum() == R[i]['ndet'] and tuple(O[i - k * ch].astype(int).tolist()) == tuple(R[i]['true']); out.append(D[i - k * ch])
    return out
if __name__ == '__main__':
    os.makedirs('logs/escalate_relay', exist_ok=True)
    if sys.argv[1] == '--timing':
        cell, lib = sys.argv[2:4]; A, R, N, rk, fail = setup(cell, lib); rng = np.random.default_rng(3); init(A['circuit'], True)
        for name, pool in (('gate 5%', np.nonzero(rk['LG'] < .05 * N)[0]), ('rest', np.nonzero(rk['LG'] >= .05 * N)[0])):
            S = shots(A, R, N, np.sort(rng.choice(pool, 150, replace=False))); tb, tr = [], []
            for s in S:
                s = s.astype(np.uint8); t = time.perf_counter(); G['b'].decode(s); tb.append(time.perf_counter() - t); tr.append(work(s)[2])
            print(f'{cell} {name}: BP-LSD mean {np.mean(tb)*1e3:.1f} ms p99 {np.quantile(tb,.99)*1e3:.0f} | Relay mean {np.mean(tr)*1e3:.1f} ms p99 {np.quantile(tr,.99)*1e3:.0f}', flush=True)
        sys.exit()
    cell, lib, procs = sys.argv[1], sys.argv[2], int(sys.argv[3]); A, R, N, rk, fail = setup(cell, lib)
    rnd = np.random.default_rng(11).random(N) < .02; take = fail | rnd
    for n in rk: take |= rk[n] < round(.05 * N)
    sel = np.nonzero(take)[0]; t0 = time.time()
    with Pool(procs, initializer=init, initargs=(A['circuit'],)) as p: res = p.map(work, shots(A, R, N, sel), chunksize=2)
    after = fail.copy(); rf = np.zeros(N, bool); ok = np.ones(N, bool)
    for i, (lam, good, _) in zip(sel, res): ok[i] = good; rf[i] = lam != tuple(R[i]['true']); after[i] = rf[i] if good else fail[i]
    pickle.dump(dict(sel=sel, res=res, after=after, fail=fail, rk=rk, rnd=rnd), open(f'logs/escalate_relay/{cell}.pkl', 'wb'))
    F = fail.sum(); W = np.random.default_rng(1).poisson(1, (2000, N)).astype(np.int16)
    with open(f'logs/escalate_relay/{cell}.txt', 'w') as f:
        def p(*x): print(*x, flush=True); print(*x, file=f, flush=True)
        nb = (after & ~fail & rnd).sum()
        p(f'=== {cell}: N={N} base fails={F} ({F/N:.4%}); Relay ran on {len(sel)} shots, invalid {int((~ok).sum())}, {time.time()-t0:.0f}s')
        p(f'Relay on all: {(after & fail).sum()} of the base failures remain + HT {nb/.02:.0f} new failures ({nb} seen in the 2% sample)')
        for x in (.01, .02, .05):
            left = {n: np.where(r < round(x * N), after, fail) for n, r in rk.items()}; s = f'escalate {x:.0%}:'
            for n, l in left.items():
                s += f'  {n} {l.sum()} left (-{1-l.sum()/F:.0%})'
                if n != 'LG': lo, hi = np.quantile(W @ (l.astype(int) - left['LG'].astype(int)), [.025, .975]); s += f' [vs LG {lo:+.0f},{hi:+.0f}]'
            g = rk['LG'] < round(x * N); p(s + f'  | LG gate: fixed {(g & fail & ~after).sum()}, broken {(g & ~fail & after).sum()}')
