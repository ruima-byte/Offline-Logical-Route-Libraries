"""Exact anchored gap by integer programming (SCIP): min w(e') s.t. H e' = s, L e' != L e_hat, minus w(e_hat).
One problem per shot: binary y_i = [observable i differs from e_hat], sum y >= 1. The library gap gives a feasible start e_hat+z*, hence the cutoff.
usage: exact_gap.py CELL LIB TLIM PROCS NFAIL NOTHER [SEED [LO HI]]  (LO HI: take ALL shots with LO <= LG <= HI instead)   CELL = logs/final/CELL.pkl, or gnn:MODEL (logs/gnn/MODEL_*.pkl) -> logs/exact/CELL_SEED.pkl"""
import sys, os, glob, time, pickle, numpy as np
from multiprocessing import Pool
G = {}
def load(cell, lib):
    import lgq, stim; from dem import dem_matrices
    if cell.startswith('gnn:'):
        import gnn_compare as g; m = cell[4:]; mp, w, n = g.cols(m); R = [x for f in sorted(glob.glob(f'logs/gnn/{m}_[0-9]*.pkl')) for x in pickle.load(open(f, 'rb'))['res']]
        H, L, q = dem_matrices(stim.Circuit.from_file(f'circuits/gnn_{m}_x1.stim')); sup = [mp[x[1]].astype(np.int32) for x in R]; f = np.array([x[0] for x in R])
    else:
        from lib_study import cell as C; D = C(cell); H, L, w, sup, f = D['H'], D['L'], D['w'], D['sups'], D['fail']
    Z = [tuple(z) for z in pickle.load(open(lib, 'rb'))['lib']]; LG, arg, _ = lgq.batch(lgq.build(Z, w, H.shape[1]), sup, reps=1); return H, L, w, sup, f, Z, LG, arg
def solve(i):
    from pyscipopt import Model, quicksum
    H, L, w, sup, tl = G['H'], G['L'], G['w'], G['sup'][i], G['tl']; n = H.shape[1]; eh = np.zeros(n, np.uint8); eh[sup] = 1; z = np.zeros(n, np.uint8); z[list(G['Z'][G['arg'][i]])] = 1; e1 = eh ^ z
    t = time.time(); m = Model(); m.hideOutput(); m.setParam('limits/time', tl); x = [m.addVar(vtype='B', obj=float(w[j])) for j in range(n)]; y = [m.addVar(vtype='B') for _ in L]; sol = m.createSol(); K = []
    for j in range(n): m.setSolVal(sol, x[j], int(e1[j]))
    s = (H @ eh) % 2; l = (L @ eh.astype(int)) % 2
    for r in range(H.shape[0]):
        J = np.nonzero(H[r])[0]; k = m.addVar(vtype='I', lb=0, ub=len(J) // 2); m.addCons(quicksum(x[j] for j in J) - 2 * k == int(s[r])); m.setSolVal(sol, k, int(e1[J].sum() - s[r]) // 2)
    for a in range(len(L)):
        J = np.nonzero(L[a])[0]; k = m.addVar(vtype='I', lb=0, ub=len(J) // 2 + 1); d = int(L[a].astype(int) @ z) % 2; v = int(e1[J].sum()); par = int(l[a])   # sum x = par xor y (mod 2)
        if par: m.addCons(quicksum(x[j] for j in J) + y[a] - 2 * k == 1); kk = (v + d - 1) // 2
        else: m.addCons(quicksum(x[j] for j in J) - y[a] - 2 * k == 0); kk = (v - d) // 2
        m.setSolVal(sol, y[a], d); m.setSolVal(sol, k, kk)
    m.addCons(quicksum(y) >= 1); ok = m.addSol(sol); m.optimize(); w0 = float(w[sup].sum()); st = m.getStatus()
    b = m.getBestSol(); e2 = np.array([round(m.getSolVal(b, v)) for v in x], np.uint8); assert ((H @ e2) % 2 == s).all() and ((L @ e2.astype(int)) % 2 != l).any()   # independent check of the solution
    return i, st, float(w[e2 == 1].sum()) - w0, m.getDualbound() - w0, time.time() - t, bool(ok), np.nonzero(e2)[0].astype(np.int32), tuple(int(v) for v in (L @ e2.astype(int)) % 2)
if __name__ == '__main__':
    cell, lib, tl, pr, nf, no = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); seed = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    H, L, w, sup, f, Z, LG, arg = load(cell, lib); G.update(H=H, L=L, w=w, sup=sup, Z=Z, arg=arg, tl=tl); r = np.random.default_rng(seed); fi = np.nonzero(f)[0]; N = len(f)
    A = r.permutation(fi)[:nf]; B = r.choice(N, no, replace=False); idx = list(dict.fromkeys(A.tolist() + B.tolist()))
    if len(sys.argv) > 8: lo, hi = map(float, sys.argv[8:10]); idx = np.nonzero((LG >= lo - 1e-9) & (LG <= hi + 1e-9))[0].tolist(); A = B = None
    idx = [int(i) for i in idx]
    os.makedirs('logs/exact', exist_ok=True); t0 = time.time()
    with Pool(pr) as p: 
        R = []
        for x in p.imap_unordered(solve, idx, chunksize=1):
            R.append(x); print(f'fail={int(f[x[0]])} LG={LG[x[0]]:7.2f} best={x[2]:7.2f} bound={x[3]:7.2f} {x[1]} {x[4]:.0f}s', flush=True)
    pickle.dump(dict(cell=cell, lib=lib, N=N, F=len(fi), fails=A, rnd=B, R=R, LG={i: LG[i] for i in idx}, f={i: f[i] for i in idx}, tl=tl), open(f'logs/exact/{cell.replace(":", "_")}_{seed}.pkl', 'wb'))
    print(f'{cell}: rows {H.shape[0]} cols {H.shape[1]}; {len(R)} shots, optimal {sum(x[1] == "optimal" for x in R)}, start accepted {sum(x[5] for x in R)}, {time.time()-t0:.0f}s')
