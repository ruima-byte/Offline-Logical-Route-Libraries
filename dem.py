"""Circuit-level BB-code memory experiment (Z basis) -> detector error model matrices.
Simple schedule: per round, Z checks (CNOT data->anc, one layer per polynomial term = permutation), then X checks.
NOT the Bravyi et al. depth-8 circuit; circuit distance may be below d (hook errors)."""
import numpy as np, stim
from bb import BB72, BB144, logicals

def term_perms(code):
    """Recreate the term permutation matrices for Hx=[A|B], Hz=[B^T|A^T]."""
    from bb import shift
    if code == 72: l, m = 6, 6
    else: l, m = 12, 6
    x = lambda k: np.kron(shift(l, k), np.eye(m, dtype=np.uint8))
    y = lambda k: np.kron(np.eye(l, dtype=np.uint8), shift(m, k))
    A = [x(3), y(1), y(2)]; B = [y(3), x(1), x(2)]
    return A, B

def build_circuit(code, rounds, p):
    from bb import bb
    Hx, Hz = (BB72() if code == 72 else BB144())
    n = Hx.shape[1]; half = n // 2; mz = Hz.shape[0]; mx = Hx.shape[0]
    A, B = term_perms(code)
    # Hz = [B^T | A^T]: Z-check c touches left data j where B_k^T[c,j]=1, right data half+j where A_k^T[c,j]=1
    zl = [(Bk.T, 0) for Bk in B] + [(Ak.T, half) for Ak in A]
    xl = [(Ak, 0) for Ak in A] + [(Bk, half) for Bk in B]      # Hx = [A | B]
    assert (sum(P for P, o in zl[:3]) % 2 == Hz[:, :half]).all() and (sum(P for P, o in zl[3:]) % 2 == Hz[:, half:]).all()
    assert (sum(P for P, o in xl[:3]) % 2 == Hx[:, :half]).all()
    data = list(range(n)); za = [n + c for c in range(mz)]; xa = [n + mz + c for c in range(mx)]
    c = stim.Circuit(); c.append('R', data + za + xa); c.append('X_ERROR', data, p)
    L = logicals(Hx, Hz); nmeas = 0; zrec = {}; xrec = {}
    for r in range(rounds):
        c.append('DEPOLARIZE1', data, p)
        # Z checks
        c.append('R', za); c.append('X_ERROR', za, p)
        for P, off in zl:
            pairs = []
            for ch in range(mz):
                j = int(np.nonzero(P[ch])[0][0]); pairs += [data[off + j], za[ch]]
            c.append('CX', pairs); c.append('DEPOLARIZE2', pairs, p)
        c.append('X_ERROR', za, p); c.append('M', za)
        for ch in range(mz): zrec[(r, ch)] = nmeas + ch
        nmeas += mz
        # X checks
        c.append('R', xa); c.append('X_ERROR', xa, p); c.append('H', xa); c.append('DEPOLARIZE1', xa, p)
        for P, off in xl:
            pairs = []
            for ch in range(mx):
                j = int(np.nonzero(P[ch])[0][0]); pairs += [xa[ch], data[off + j]]
            c.append('CX', pairs); c.append('DEPOLARIZE2', pairs, p)
        c.append('H', xa); c.append('DEPOLARIZE1', xa, p); c.append('X_ERROR', xa, p); c.append('M', xa)
        for ch in range(mx): xrec[(r, ch)] = nmeas + ch
        nmeas += mx
        rec = lambda k: stim.target_rec(k - nmeas)
        for ch in range(mz):
            t = [rec(zrec[(r, ch)])] + ([rec(zrec[(r-1, ch)])] if r else [])
            c.append('DETECTOR', t)
        if r:
            for ch in range(mx): c.append('DETECTOR', [rec(xrec[(r, ch)]), rec(xrec[(r-1, ch)])])
    c.append('X_ERROR', data, p); c.append('M', data); dbase = nmeas; nmeas += n
    rec = lambda k: stim.target_rec(k - nmeas)
    for ch in range(mz):
        c.append('DETECTOR', [rec(dbase + j) for j in np.nonzero(Hz[ch])[0]] + [rec(zrec[(rounds-1, ch)])])
    for i, row in enumerate(L):
        c.append('OBSERVABLE_INCLUDE', [rec(dbase + j) for j in np.nonzero(row)[0]], i)
    return c

def dem_matrices(circ, return_keys=False):
    dem = circ.detector_error_model(decompose_errors=False)
    nd, no = dem.num_detectors, dem.num_observables
    cols = {}
    for inst in dem.flattened():
        if inst.type != 'error': continue
        q = inst.args_copy()[0]; dets, obs = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id(): dets.append(t.val)
            elif t.is_logical_observable_id(): obs.append(t.val)
        key = (tuple(sorted(dets)), tuple(sorted(obs)))
        if key in cols: q0 = cols[key]; cols[key] = q0 * (1 - q) + q * (1 - q0)
        else: cols[key] = q
    keys = list(cols); m = len(keys)
    H = np.zeros((nd, m), np.uint8); L = np.zeros((no, m), np.uint8); q = np.array([cols[k] for k in keys])
    for j, (d, o) in enumerate(keys):
        H[list(d), j] = 1; L[list(o), j] = 1
    return (H, L, q, keys) if return_keys else (H, L, q)

if __name__ == '__main__':
    import sys
    for code, T in [(72, 6), (144, 6), (144, 12)]:
        circ = build_circuit(code, T, 0.003)
        H, L, q = dem_matrices(circ)
        print(code, T, 'detectors', H.shape[0], 'mechanisms', H.shape[1], 'col wt max', H.sum(0).max(),
              'row wt max', H.sum(1).max(), 'obs', L.shape[0])
        # quick sanity: sampler syndromes consistent
        s, o = circ.compile_detector_sampler(seed=1).sample(5, separate_observables=True)
        print('  mean dets/shot', s.sum(1).mean())
        try:
            e = circ.shortest_graphlike_error(ignore_ungraphlike_errors=True)
            print('  graphlike distance upper bound', len(e))
        except Exception as ex: print('  graphlike search:', type(ex).__name__, ex)

def scale_noise(circ, factor):
    """Multiply every noise-channel probability of a stim circuit by factor (SI1000 -> p*factor)."""
    import stim
    NOISE = {'DEPOLARIZE1', 'DEPOLARIZE2', 'X_ERROR', 'Y_ERROR', 'Z_ERROR', 'PAULI_CHANNEL_1', 'PAULI_CHANNEL_2'}
    out = stim.Circuit()
    for inst in circ:
        if isinstance(inst, stim.CircuitRepeatBlock):
            out.append(stim.CircuitRepeatBlock(inst.repeat_count, scale_noise(inst.body_copy(), factor)))
        elif inst.name in NOISE or inst.name in ('M', 'MR', 'MX', 'MRX') and inst.gate_args_copy():
            out.append(stim.CircuitInstruction(inst.name, inst.targets_copy(), [a * factor for a in inst.gate_args_copy()]))
        else: out.append(inst)
    return out
