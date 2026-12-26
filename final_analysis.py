"""Final (frozen, fresh-seed) evaluation analysis, spec in 实验记录 §6x. For each cell (base pkl + ar_final pkl):
 - cascade (LG gate g = 5% main, 10% secondary; AR at frozen b_f on gated shots): abort rate and fails left (both exact);
 - AR alone at b in bs: HT abort estimate from fails + random stratum, fails left exact; interpolated at the cascade's abort;
 - weight-gate / cluster-gate cascade at 5% with the same b_f (exact);
 - library gap alone at the cascade's abort;
 - Poisson-bootstrap 95% CI of (AR-alone-interpolated left - cascade left) and of (weight-gate left - LG-gate left)."""
import sys, pickle, json, numpy as np, stim
from dem import dem_matrices
import lgq
def analyse(name, base, arp, lib, B=400, seed=0):
    C = pickle.load(open(base, 'rb')); R = C['res']; N = len(R); X = pickle.load(open(arp, 'rb'))
    H, L, q = dem_matrices(stim.Circuit.from_file(C['args']['circuit'])); w = np.log((1 - q) / q)
    I = lgq.build(pickle.load(open(lib, 'rb'))['lib'], w, H.shape[1]); LG, _, _ = lgq.batch(I, [np.asarray(r['sup'], np.int32) for r in R], reps=1)
    fail = np.array([r['lam'] != r['true'] for r in R]); wb = np.array([r['wb'] for r in R]); F = int(fail.sum())
    sel = X['sel']; bf = X['bf']; bs = sorted(X['bs'])
    rej = {b: np.zeros(N, bool) for b in set(bs) | {bf}}; has = {b: np.zeros(N, bool) for b in rej}
    for j, i in enumerate(sel):
        for b, acc in X['res'][j]['accept'].items(): has[b][i] = True; rej[b][i] = not acc
    full = np.zeros(N, bool); full[sel[X['full']]] = True; inv = np.zeros(N); inv[sel[X['full']]] = 1 / X['pi_full'][X['full']]
    gl10 = np.zeros(N, bool); gl10[sel[X['gl']]] = True
    oL = np.lexsort((-wb, LG)); rankL = np.empty(N, int); rankL[oL] = np.arange(N)
    gl_fracs = [g for g in (.05, .10) if g <= X['gL'] + 1e-12] or [X['gL']]
    gates = {f'库差距门卫 {g*100:g}%': rankL < int(round(g * N)) for g in gl_fracs}
    gw = np.zeros(N, bool); gw[sel[X['gw']]] = True; gates[f"权重门卫 {X['gW']*100:g}%"] = gw
    if X['gc'].any(): gc = np.zeros(N, bool); gc[sel[X['gc']]] = True; gates[f"簇范数门卫 {X['gW']*100:g}%"] = gc
    for g, m in gates.items(): assert has[bf][m].all(), g
    def stats(wt):  # wt: per-shot bootstrap weights (ones for point estimate)
        out = {}
        Fw = (wt * fail).sum(); Nw = wt.sum()
        abA = np.array([(wt * inv * rej[b] * full).sum() / Nw for b in bs]); lfA = np.array([Fw - (wt * (rej[b] & fail)).sum() for b in bs])
        o = np.argsort(abA)
        for g, m in gates.items():
            r = m & rej[bf]; ab = (wt * r).sum() / Nw; lf = Fw - (wt * (r & fail)).sum()
            ar_i = np.interp(ab, abA[o], lfA[o]) if abA.min() <= ab <= abA.max() else np.nan
            out[g] = (ab, lf, ar_i)
        out['_AR'] = (abA, lfA); return out
    P = stats(np.ones(N)); rng = np.random.default_rng(seed); Bs = [stats(rng.poisson(1.0, N).astype(float)) for _ in range(B)]
    def lg_alone(ab): k = int(round(ab * N)); return int(F - fail[oL[:k]].sum())
    print(f'\n### {name}（新种子，{N} 次，{F} 个失败，b_f={bf}）\n')
    print('AR 单独用：' + '；'.join(f'b={b:g} 丢 {a*100:.3f}% 剩 {int(l)}' for b, a, l in zip(bs, *P['_AR'])) + '\n')
    print('| 方案（AR 只在门卫内运行） | AR 运行比例 | 丢弃率 | 剩下的失败 | AR 单独用（同丢弃率） | 差（AR 单独 − 本方案）95% CI | 库差距单独用（同丢弃率） |')
    print('|---|---|---|---|---|---|---|')
    res = dict(name=name, N=N, fails=F, bf=bf, AR=[(b, float(a), int(l)) for b, a, l in zip(bs, *P['_AR'])], rows={})
    for g in gates:
        ab, lf, ari = P[g]; d = np.array([s[g][2] - s[g][1] for s in Bs]); d = d[np.isfinite(d)]
        ci = f'[{np.quantile(d, .025):+.0f}, {np.quantile(d, .975):+.0f}]' if len(d) > B // 2 and np.isfinite(ari) else '—'
        frac = gates[g].mean()
        print(f"| {g} | {frac*100:.1f}% | {ab*100:.3f}% | **{int(lf)}** | {'%.0f' % ari if np.isfinite(ari) else '超出 AR 曲线范围'} | {ci} | {lg_alone(ab)} |")
        res['rows'][g] = dict(frac=float(frac), abort=float(ab), left=int(lf), ar_interp=float(ari), ci=ci, lg_alone=lg_alone(ab))
    main = next(iter(gates))
    for other in [k for k in gates if not k.startswith('库差距')]:
        d = np.array([s[other][1] - s[main][1] for s in Bs])
        print(f"\n{other} − {main} 的剩余失败差：{P[other][1]-P[main][1]:+.0f}，95% CI [{np.quantile(d,.025):+.0f}, {np.quantile(d,.975):+.0f}]；"
              f"丢弃率 {P[other][0]*100:.3f}% 对 {P[main][0]*100:.3f}%")
    return res
if __name__ == '__main__':
    cells = [('BB72 ×1 BP-LSD', '72_x1_lsd', 'lib72_r6_x2_learned'), ('BB108 ×1 BP-LSD', '108_x1_lsd', 'lib108_r10_x2_learned'),
             ('BB144 ×1 BP-LSD', '144_x1_lsd', 'lib144_x2_learned_len14'), ('BB72 ×1 Relay-BP', '72_x1_relay', 'lib72_relay_learned'),
             ('BB72 ×1.5 Relay-BP', '72_x1.5_relay', 'lib72_relay_learned')]
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        S = '/tmp/claude-1000/s/279917325708/scratchpad'; analyse('测试', f'{S}/fake_cell.pkl', f'{S}/arf_test.pkl', 'lib72_r6_x2_learned.pkl', B=50); sys.exit()
    import os; out = []
    for n, c, l in cells:
        if os.path.exists(f'logs/final/ar_{c}.pkl'): out.append(analyse(n, f'logs/final/{c}.pkl', f'logs/final/ar_{c}.pkl', f'{l}.pkl'))
    json.dump(out, open('logs/final/final_analysis.json', 'w'), default=float)
