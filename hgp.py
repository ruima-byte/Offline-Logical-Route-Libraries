"""Hypergraph-product code without translation symmetry: product of a random (3,4)-regular classical code [12,3,d] with itself -> [[225,9,d]].
Z-basis memory, uniform circuit noise, Z checks then X checks, CNOT layers from an edge colouring; Z-type detectors only, coordinates (check, 0, round).
usage: hgp.py P ROUNDS OUT.stim   (code fixed by its search: best distance, trivial automorphism group, first seed)"""
import sys, itertools, numpy as np, stim, networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher
from bb import nullspace, logicals
def classical():
    best = None
    for seed in range(4000):
        g = np.random.default_rng(seed); s = g.permutation(np.repeat(np.arange(9), 4)).reshape(12, 3)
        if any(len(set(x)) < 3 for x in s): continue
        h = np.zeros((9, 12), np.uint8)
        for v, x in enumerate(s): h[x, v] = 1
        N = np.atleast_2d(nullspace(h))
        if N.shape[0] != 3: continue
        d = min(int((np.array(c) @ N % 2).sum()) for c in itertools.product((0, 1), repeat=3) if any(c))
        if best is not None and d <= best[0]: continue
        G = nx.Graph([(('v', v), ('c', c)) for c, v in zip(*np.nonzero(h))]); nx.set_node_attributes(G, {x: x[0] for x in G}, 't')
        if sum(1 for _ in itertools.islice(GraphMatcher(G, G, node_match=lambda a, b: a['t'] == b['t']).isomorphisms_iter(), 2)) == 1: best = (d, seed, h)
    return best
def layers(H):   # proper edge colouring of the Tanner graph with max-degree colours (peel perfect matchings of the padded regular graph)
    E = {(c, j) for c, j in zip(*np.nonzero(H))}; out = []
    while E:
        deg = {}
        for c, j in E: deg[('c', c)] = deg.get(('c', c), 0) + 1; deg[('v', j)] = deg.get(('v', j), 0) + 1
        D = max(deg.values()); G = nx.Graph(); G.add_weighted_edges_from([(('c', c), ('v', j), 1 + 1000 * ((deg[('c', c)] == D) + (deg[('v', j)] == D))) for c, j in sorted(E)])
        M = [(a, b) if a[0] == 'c' else (b, a) for a, b in nx.max_weight_matching(G)]; M = sorted((a[1], b[1]) for a, b in M); out.append(M); E -= set(M)
    return out
def code():
    d, seed, h = classical(); m, n = h.shape; I = lambda k: np.eye(k, dtype=np.uint8)
    return d, seed, h, np.hstack([np.kron(h, I(n)), np.kron(I(m), h.T)]), np.hstack([np.kron(I(n), h), np.kron(h.T, I(m))])
def circuit(Hx, Hz, L, R, p):
    n, mz, mx = Hx.shape[1], len(Hz), len(Hx); data = list(range(n)); za = [n + i for i in range(mz)]; xa = [n + mz + i for i in range(mx)]; lz, lx = layers(Hz), layers(Hx); c = stim.Circuit()
    for i in range(n + mz + mx): c.append('QUBIT_COORDS', [i], (i, 0))
    c.append('R', data + za + xa); c.append('X_ERROR', data, p); T = stim.target_rec
    for r in range(R):
        c.append('DEPOLARIZE1', data, p); c.append('X_ERROR', za, p); c.append('H', xa); c.append('Z_ERROR', xa, p)
        for M in lz: q = [int(x) for a, b in M for x in (b, za[a])]; c.append('CX', q); c.append('DEPOLARIZE2', q, p)
        for M in lx: q = [int(x) for a, b in M for x in (xa[a], b)]; c.append('CX', q); c.append('DEPOLARIZE2', q, p)
        c.append('H', xa); c.append('X_ERROR', za + xa, p); c.append('MR', za + xa)
        for i in range(mz): c.append('DETECTOR', [T(i - mz - mx)] + ([T(i - 2 * (mz + mx))] if r else []), (i, 0, r))
    c.append('X_ERROR', data, p); c.append('M', data)
    for i in range(mz): c.append('DETECTOR', [T(int(j) - n) for j in np.nonzero(Hz[i])[0]] + [T(i - mz - mx - n)], (i, 0, R))
    for k, l in enumerate(L): c.append('OBSERVABLE_INCLUDE', [T(int(j) - n) for j in np.nonzero(l)[0]], k)
    return c
if __name__ == '__main__':
    d, seed, h, Hx, Hz = code(); assert not (Hx.astype(int) @ Hz.T % 2).any(); L = np.atleast_2d(logicals(Hx, Hz)); p, R = float(sys.argv[1]), int(sys.argv[2])
    assert not (Hx.astype(int) @ L.T % 2).any(), 'observables must commute with X checks'
    c = circuit(Hx, Hz, L, R, p); c.to_file(sys.argv[3]); dem = c.detector_error_model()
    print(f'classical [12,3,{d}] seed {seed}, trivial automorphism group; HGP n={Hx.shape[1]} k={len(L)}; layers Z {len(layers(Hz))} X {len(layers(Hx))}; detectors {c.num_detectors}, faults {dem.num_errors}, p={p}')
