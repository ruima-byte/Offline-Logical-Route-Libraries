"""Backlog model with the CLEAN per-shot timings of logs/timing_clean (ar_timing2.py). One memory shot (R rounds, the circuit's own
round count) is one decoding block; blocks arrive every R*T_round. Service-time distribution: stratum drawn with its true frequency
(LG top 5% / 5-10% / rest), then a timed shot from that stratum. Assumptions: implementation speed-up s applies equally to every decode;
the library-gap query costs its measured mean; AR = two re-weighted decodes at b_f.
 A (serial)   : one worker does base + LG + AR (if triggered) for each block, FIFO.
 B (two-tier) : one fast worker does base + LG; triggered blocks go to K AR workers (FIFO, parallel).
Reports the shortest round time that keeps all utilisations < 1 (scales as 1/s), and p99 block latency at a common round time\n(1.25x the serial AR-on-all minimum, where every plan is stable)."""
import pickle, heapq, json, numpy as np
rng = np.random.default_rng(0)
CELLS = [('BB72 BP-LSD', '72_x1_lsd', 6), ('BB72 Relay-BP', '72_x1_relay', 6), ('BB108 BP-LSD', '108_x1_lsd', 10), ('BB144 BP-LSD', '144_x1_lsd', 12)]
def draw(D, n):
    T = D['T']; fr = D['strata']; names = list(fr); p = np.array([fr[s] for s in names]); p = p / p.sum()
    by = {s: np.array([(v[1], v[2]) for v in T.values() if v[0] == s]) for s in names}
    st = rng.choice(len(names), n, p=p); tb = np.empty(n); ta = np.empty(n)
    for j, s in enumerate(names):
        m = st == j; pick = by[s][rng.integers(0, len(by[s]), m.sum())]; tb[m] = pick[:, 0]; ta[m] = pick[:, 1]
    return tb + D['tq'].mean() / 1e9, ta, st == 0   # gate = stratum 0 (top 5%)
def serial(svc, gap):
    W = 0.0; out = np.empty(len(svc))
    for i, s in enumerate(svc): out[i] = W + s; W = max(0.0, W + s - gap)
    return out
def twotier(f, ar, trig, gap, K):
    tf = serial(f, gap); done = tf.copy(); free = [0.0] * K; arr = np.arange(len(f)) * gap
    for i in np.nonzero(trig)[0]: t0 = max(heapq.heappop(free), arr[i] + tf[i]); done[i] = t0 + ar[i] - arr[i]; heapq.heappush(free, t0 + ar[i])
    return done
res = {}; n = 200000
fmt = lambda x: f'{x*1e3:.3g} ms'
print('所有时间都按实现加速 1 倍（现在的 Python/虚拟机实现）；实现加速 s 倍时全部除以 s，比值不变。')
for name, c, R in CELLS:
    D = pickle.load(open(f'logs/timing_clean/{c}.pkl', 'rb')); f, ar, gate = draw(D, n)
    plans = (('不复查', np.zeros(n, bool)), ('级联 5%', gate), ('AR 全跑', np.ones(n, bool)))
    ser = {l: (f + ar * t).mean() / R for l, t in plans}
    tier = {l: [max(f.mean(), (ar * t).mean() / K) / R for K in (1, 2, 4)] for l, t in plans}
    Ts = 1.25 * ser['AR 全跑']   # common round time at which every plan is stable
    print(f'\n### {name}（每块 {R} 轮）')
    print('| 方案 | 串行：最短每轮时间（相对不复查） | 两级 K=1 | 两级 K=2 | 两级 K=4 | 每轮 ' + fmt(Ts) + ' 时 p99 时延：串行 | 两级 K=1 |')
    print('|---|---|---|---|---|---|---|')
    for l, t in plans:
        ps = np.quantile(serial(f + ar * t, R * Ts), .99); pt = np.quantile(twotier(f, ar, t, R * Ts, 1), .99)
        print(f"| {l} | {fmt(ser[l])}（{ser[l]/ser['不复查']:.2f}×） | " + ' | '.join(fmt(x) for x in tier[l]) + f' | {fmt(ps)} | {fmt(pt)} |')
        res[f'{c}|{l}'] = dict(serial=ser[l], tier=tier[l], round_common=Ts, p99_serial=ps, p99_tier1=pt)
json.dump(res, open('logs/backlog_cascade.json', 'w'))
