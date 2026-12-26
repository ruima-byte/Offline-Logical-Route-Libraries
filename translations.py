"""Torus translations and time shifts of a BB memory circuit as DEM column maps (from build_lib144.py)."""
import numpy as np
def build_maps(c, H, L, q, keys):
    # translations: detector coords (x, y, t) shifted on the torus (x,y) and in time; partial maps for time
    co = c.get_detector_coordinates(); X = np.array([co[i][:3] for i in range(c.num_detectors)])
    qc = np.array(list(c.get_final_qubit_coordinates().values())); Px, Py = qc[:, 0].max() + 1, qc[:, 1].max() + 1
    pos = {tuple(x): i for i, x in enumerate(X.tolist())}; Ts = sorted(set(X[:, 2]))
    dkey = {}
    for j, (d, o) in enumerate(keys): dkey.setdefault(tuple(sorted(d)), []).append(j)
    def colmap(dx, dy, dt):
        dm = {i: pos.get(((x[0] + dx) % Px, (x[1] + dy) % Py, x[2] + dt), -1) for i, x in enumerate(X.tolist())}
        cm = np.full(len(keys), -1)
        for j, (d, o) in enumerate(keys):
            if not d: continue
            t_ = tuple(sorted(dm[x] for x in d))
            if -1 in t_: continue
            cand = [k for k in dkey.get(t_, []) if np.isclose(q[k], q[j])]
            if len(cand) == 1: cm[j] = cand[0]
        return cm
    maps = []
    for dx in range(int(Px)):
        for dy in range(int(Py)):
            m = colmap(dx, dy, 0)
            if (m >= 0).mean() > 0.95: maps.append(((dx, dy), m))
    print('spatial symmetries', len(maps), flush=True)
    tmaps = [colmap(0, 0, dt) for dt in range(-int(Ts[-1]), int(Ts[-1]) + 1) if dt != 0]
    return maps, tmaps
def closure(base, maps, tmaps, undet_logical):
    lib = set()
    for z in base:
        for zz in [z] + [tuple(sorted(m[list(z)])) for m in tmaps if (m[list(z)] >= 0).all()]:
            for _, m in maps:
                img = tuple(sorted(m[list(zz)].tolist()))
                if -1 not in img and undet_logical(img): lib.add(img)
    return lib
