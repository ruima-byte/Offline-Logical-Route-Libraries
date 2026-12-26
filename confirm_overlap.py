"""Overlap of library gap and iteration count on the fresh confirmation shots (from logs/confirm/*.pkl) -> logs/confirm/overlap.txt"""
import pickle, numpy as np
o = open('logs/confirm/overlap.txt', 'w')
for t in 'SU':
    d = pickle.load(open(f'logs/confirm/{t}_shots_dec.pkl', 'rb'))
    f, r = d['fail'], d['r']; F = f.sum(); N = len(f)
    for m, B in (('2x', 2 * F), ('1%', round(.01 * N))):
        a, b = r['LG'][f] < B, r['iterations'][f] < B; s = f'{t} {m}: both {(a&b).mean():.1%} only LG {(a&~b).mean():.1%} only iter {(~a&b).mean():.1%} neither {(~a&~b).mean():.1%}'; print(s); print(s, file=o)
