"""Enumerate low-weight undetectable logical fault sets z (Hz=0, Lz!=0) of a circuit's full DEM with tropidist.
Saves columns as (det tuple, obs tuple) keys so they can be mapped onto any DEM column ordering."""
import sys, os, time, pickle, argparse
TD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'third_party', 'tropidist'); sys.path.insert(0, TD)
from cdist import problem as P, search as S
ap = argparse.ArgumentParser(); ap.add_argument('--circuit', default=os.path.join(TD, 'circuits', 'bb72_r6_Z.stim'))
ap.add_argument('--K', type=int, nargs='+', default=[6]); ap.add_argument('--tlim', type=float, default=3600)
ap.add_argument('--cap', type=int, default=5_000_000); ap.add_argument('--dp', type=int, default=2); ap.add_argument('--out', default='lib_bb72_r6.pkl')
a = ap.parse_args()
p = P.load_dem_problem(a.circuit)
bits = lambda x: tuple(i for i in range(x.bit_length()) if (x >> i) & 1)
keys = [(bits(h), bits(l)) for h, l in zip(p.h, p.l)]
Sr = S.Searcher(p); Sr.build_exclusions()
tab = S.Table(p, a.dp, load=0.5, labelfree=Sr.labelfree); Sr.add_table(tab, exact=True)
lib = {}
for K in a.K:
    t = time.time()
    r = Sr.search(K, enum_all=True, time_limit=a.tlim, sol_cap=a.cap)
    sols = [s for s in r['solutions'] if len(s) == K]
    print(f'K={K}: status={r["status"]} nsol_found={r["nsol_found"]} recorded={len(sols)} complete={r["solutions_complete"]} '
          f'{time.time()-t:.1f}s threads={r.get("threads")}', flush=True)
    lib[K] = dict(sols=[tuple(s) for s in sols], status=r['status'], complete=r['solutions_complete'])
pickle.dump(dict(keys=keys, lib=lib), open(a.out, 'wb'))
