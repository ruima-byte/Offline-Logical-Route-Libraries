"""Recipe v2 (pre-registered in 实验记录 §7e): one library per code, decoder-agnostic.
  Z_v2 = closure( learned base routes of every frozen v1 library of the code
                  ∪ residual cores of length <= d+2 from the x1-noise training runs of hit_rate.py (all decoders of the code) )
         ∪ data-free shortest routes of length d (BB72: complete enumeration; BB108/BB144: single-round-window enumeration)
closure = torus translations + time shifts (translations.py). Writes libs/lib{code}_v2.pkl and logs/v2/build.txt (sizes + sha256)."""
import os, pickle, hashlib, numpy as np, stim, scipy.sparse as sp
from dem import dem_matrices
from translations import build_maps, closure
SPEC = {   # code: (d, circuit for maps, learned base sources [(file, max_len)], hit_rate training pkls, data-free file)
    '72': (6, 'circuits/bb72_r6_Z_x2.stim', [('lib72_r6_x2_learned', 99), ('lib72_relay_learned', 99)],
           ['logs/hit_rate/72_x1_relay.pkl', 'logs/hit_rate/72_x1_lsd.pkl'], 'lib72_complete'),
    '108': (8, 'circuits/bb108_r10_Z_x2.stim', [('lib108_r10_x2_learned', 99)], ['logs/hit_rate/108_x1_lsd.pkl'], 'lib108_datafree_T1_K10'),
    '144': (10, 'circuits/bb144_r12_Z_x2.stim', [('lib144_x2_partial', 14)], ['logs/hit_rate/144_x1_lsd.pkl'], 'lib144_datafree_T1_K12')}
os.makedirs('libs', exist_ok=True); os.makedirs('logs/v2', exist_ok=True); log = open('logs/v2/build.txt', 'a')
def p(*s): print(*s, flush=True); print(*s, file=log, flush=True)
for code, (d, circ_path, srcs, hits, free) in SPEC.items():
    circ = stim.Circuit.from_file(circ_path); H, L, q, keys = dem_matrices(circ, return_keys=True); Hs, Ls = sp.csc_matrix(H), sp.csc_matrix(L)
    und = lambda cols: not (np.asarray(Hs[:, list(cols)].sum(1)).ravel() % 2).any() and (np.asarray(Ls[:, list(cols)].sum(1)).ravel() % 2).any()
    base = set()
    for f, lmax in srcs: base |= {tuple(z) for z in pickle.load(open(f + '.pkl', 'rb'))['base'] if len(z) <= lmax}
    cores = set()
    for h in hits: cores |= {tuple(c) for c, k in pickle.load(open(h, 'rb'))['cores'] if c and len(c) <= d + 2}
    assert all(und(z) for z in base | cores)
    maps, tmaps = build_maps(circ, H, L, q, keys); Z = closure(sorted(base | cores), maps, tmaps, und)
    fr = {tuple(z) for z in pickle.load(open(free + '.pkl', 'rb'))['lib'] if len(z) == d}; Z |= fr
    out = f'libs/lib{code}_v2.pkl'; pickle.dump(dict(circuit=circ_path, base=sorted(base), cores=sorted(cores), free=free, lib=sorted(Z)), open(out, 'wb'))
    p(f'BB{code}: learned base {len(base)}, cores<=d+2 {len(cores)}, data-free length-d {len(fr)} -> library {len(Z)}; '
      f'sha256 {hashlib.sha256(open(out, "rb").read()).hexdigest()}')
