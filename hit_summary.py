"""Summarise logs/hit_rate/*.pkl: residual-core length vs circuit distance, share of cores found in the library,
and how the library gap behaves on those failures. -> logs/hit_rate/summary.txt"""
import pickle, os, numpy as np
CELLS = [('72_x1_relay', 6, 'BB72 ×1 Relay-BP'), ('72_x1.5_relay', 6, 'BB72 ×1.5 Relay-BP'), ('72_x1_lsd', 6, 'BB72 ×1 BP-LSD'),
         ('108_x1_lsd', 8, 'BB108 ×1 BP-LSD'), ('144_x1_lsd', 10, 'BB144 ×1 BP-LSD')]
out = open('logs/hit_rate/summary.txt', 'w')
def p(*s): print(*s); print(*s, file=out)
for c, d, name in CELLS:
    f = f'logs/hit_rate/{c}.pkl'
    if not os.path.exists(f): continue
    X = pickle.load(open(f, 'rb'))
    for lib, R in X['libs'].items():
        cl = np.array([r['core_len'] for r in R]); ci = np.array([bool(r['core_in']) for r in R]); LG = np.array([r['LG'] for r in R])
        so = np.array([r['w_hat'] > r['w_true'] + 1e-9 for r in R]); known = cl > 0; n = len(R)
        b = lambda lo, hi: ((cl >= lo) & (cl <= hi)).mean() * 100
        p(f'{name:20s} {lib:28s} N={X["N"]:6d} fails={n:4d} | core len =d {b(d, d):4.0f}%  d+1..d+2 {b(d + 1, d + 2):4.0f}%  d+3..d+5 {b(d + 3, d + 5):4.0f}%  '
          f'>d+5 {b(d + 6, 999):4.0f}%  (unknown {(~known).mean() * 100:.0f}%)  median {np.median(cl[known]) if known.any() else -1:.0f} | '
          f'core in lib {ci.mean() * 100:4.1f}%  of which LG<1: {(LG[ci] < 1).mean() * 100 if ci.any() else 0:4.0f}% | '
          f'LG<1 among fails {(LG < 1).mean() * 100:4.1f}% | w(ê)>w(e) {so.mean() * 100:4.0f}%')
