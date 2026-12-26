"""Summary of the exact anchored gaps of BB72 Relay-BP shots with LG = 0 (logs/exact/72_x1_relay_77.pkl) -> logs/exact/summary_lg0.txt"""
import pickle, numpy as np
E = pickle.load(open('logs/exact/72_x1_relay_77.pkl', 'rb')); C = pickle.load(open('logs/final/72_x1_relay.pkl', 'rb'))['res']; o = open('logs/exact/summary_lg0.txt', 'w')
def p(*x): print(*x); print(*x, file=o)
R = E['R']; f = np.array([E['f'][r[0]] for r in R]); g = np.array([r[2] for r in R]); opt = np.array([r[1] == 'optimal' for r in R]); hit = np.array([r[7] == tuple(C[r[0]]['true']) for r in R])
p(f'{len(R)} shots, {opt.sum()} optimal, {f.sum()} failures'); tie = abs(g) < 1e-3; neg = g < -1e-3
for n, m in (('true tie', tie), ('gap<0', neg), ('gap<0, >=-1', neg & (g >= -1)), ('gap<-1', g < -1)): p(f'{n}: {m.sum()} shots, {(m & f).sum()} fail ({(m & f).sum()/max(1, m.sum()):.0%}); optimum of another class is the true class in {(m & f & hit).sum()} failures')
p(f'gap<0: formula 1/(1+e^-|gap|) predicts the other class right in {(1/(1+np.exp(g[neg]))).sum():.1f} of {neg.sum()}; observed {(neg & hit).sum()}'); p('median gap of negative failures', np.median(g[neg & f]))
