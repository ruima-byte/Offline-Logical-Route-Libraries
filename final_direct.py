# Supplementary (not pre-registered): cascade vs each AR b point directly, no interpolation; paired Poisson bootstrap of abort diff and fails-left diff
import pickle, numpy as np, stim, sys
sys.path.insert(0, '.')
from dem import dem_matrices
import lgq
def go(c, lib):
    C = pickle.load(open(f'logs/final/{c}.pkl','rb')); R = C['res']; N = len(R); X = pickle.load(open(f'logs/final/ar_{c}.pkl','rb'))
    H, L, q = dem_matrices(stim.Circuit.from_file(C['args']['circuit'])); w = np.log((1-q)/q)
    I = lgq.build(pickle.load(open(lib,'rb'))['lib'], w, H.shape[1]); LG,_,_ = lgq.batch(I,[np.asarray(r['sup'],np.int32) for r in R],reps=1)
    fail = np.array([r['lam']!=r['true'] for r in R]); wb = np.array([r['wb'] for r in R]); sel = X['sel']; bf = X['bf']; bs = sorted(X['bs'])
    rej = {b: np.zeros(N,bool) for b in set(bs)|{bf}}
    for j,i in enumerate(sel):
        for b,acc in X['res'][j]['accept'].items(): rej[b][i] = not acc
    full = np.zeros(N,bool); full[sel[X['full']]] = True; inv = np.zeros(N); inv[sel[X['full']]] = 1/X['pi_full'][X['full']]
    oL = np.lexsort((-wb, LG)); rk = np.empty(N,int); rk[oL] = np.arange(N)
    rng = np.random.default_rng(0); W = [np.ones(N)] + [rng.poisson(1.,N).astype(float) for _ in range(1000)]
    F = fail.sum(); print(f'== {c}  N={N} fails={F}')
    for g in (.05,.10):
        m = (rk < round(g*N)) & rej[bf]
        for b in bs:
            ab = [((wt*m).sum() - (wt*inv*rej[b]*full).sum())/wt.sum()*100 for wt in W]   # cascade abort - AR abort (%)
            lf = [(wt*(rej[b]&fail)).sum()*-1 + (wt*(m&fail)).sum() for wt in W]          # AR left - cascade left
            ab, lf = np.array(ab), np.array(lf)
            print(f'  gate {g:.0%} vs AR b={b}: cascade abort {m.mean()*100:.3f}% / left {F-(m&fail).sum()} ; AR abort {(inv*rej[b]*full).sum()/N*100:.3f}% / left {F-(rej[b]&fail).sum()}'
                  f' | Δabort(casc−AR) {ab[0]:+.3f} [{np.quantile(ab[1:],.025):+.3f},{np.quantile(ab[1:],.975):+.3f}]  Δleft(AR−casc) {lf[0]:+.0f} [{np.quantile(lf[1:],.025):+.0f},{np.quantile(lf[1:],.975):+.0f}]')
import sys as _s
CELLS=[('72_x1_lsd','lib72_r6_x2_learned.pkl'),('72_x1_relay','lib72_relay_learned.pkl'),('72_x1.5_relay','lib72_relay_learned.pkl'),('108_x1_lsd','lib108_r10_x2_learned.pkl'),('144_x1_lsd','lib144_x2_learned_len14.pkl')]
for c,l in CELLS:
    if len(_s.argv)<2 or c in _s.argv[1:]: go(c,l)
