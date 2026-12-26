"""Library-gap query via the C kernel (csrc/liblgq.so). build(Z, w, ncol) -> index; batch(index, sups) -> LG, argmin, ns per shot."""
import ctypes, os, numpy as np
_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csrc', 'liblgq.so'))
_P = lambda t: np.ctypeslib.ndpointer(t, flags='C')
_lib.lg_batch.argtypes = [_P(np.int32), _P(np.int32), ctypes.c_int, _P(np.int32), _P(np.int32), _P(np.float64), _P(np.float64), ctypes.c_int,
                          _P(np.float64), _P(np.int32), ctypes.c_double, ctypes.c_int32, _P(np.float64), _P(np.int32), _P(np.int64)]
def build(Z, w, ncol):
    wz = np.array([w[list(z)].sum() for z in Z]); cnt = np.zeros(ncol + 1, np.int32)
    for z in Z:
        for c in z: cnt[c + 1] += 1
    ptr = np.cumsum(cnt).astype(np.int32); idx = np.empty(max(1, ptr[-1]), np.int32); fill = ptr[:-1].copy()
    for i, z in enumerate(Z):
        for c in z: idx[fill[c]] = i; fill[c] += 1
    return dict(wz=wz, ptr=ptr, idx=idx, w=np.ascontiguousarray(w, np.float64), nz=len(Z))
def batch(I, sups, reps=3):
    N = len(sups); sall = np.ascontiguousarray(np.concatenate(sups), np.int32)
    sptr = np.concatenate([[0], np.cumsum([len(s) for s in sups])]).astype(np.int32)
    ov = np.zeros(I['nz']); touched = np.zeros(I['nz'], np.int32); out = np.empty(N); arg = np.empty(N, np.int32); tns = np.empty(N, np.int64)
    for _ in range(reps):
        _lib.lg_batch(sall, sptr, N, I['ptr'], I['idx'], I['w'], I['wz'], I['nz'], ov, touched, float(I['wz'].min()), int(I['wz'].argmin()), out, arg, tns)
    return out, arg, tns
