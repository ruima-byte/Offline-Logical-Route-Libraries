"""BB codes, GF(2) helpers, Feldman/cascaded LP for 'flip logical i' with signed costs."""
import numpy as np, itertools
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csr_matrix

def shift(n, k): return np.roll(np.eye(n, dtype=np.uint8), k, axis=1)
def bb(l, m, a, b):
    x = lambda k: np.kron(shift(l, k), np.eye(m, dtype=np.uint8))
    y = lambda k: np.kron(np.eye(l, dtype=np.uint8), shift(m, k))
    term = lambda t: x(t[1]) if t[0] == 'x' else y(t[1])
    A = sum(term(t) for t in a) % 2; B = sum(term(t) for t in b) % 2
    Hx = np.hstack([A, B]); Hz = np.hstack([B.T, A.T])
    return Hx % 2, Hz % 2
BB72  = lambda: bb(6, 6,  [('x',3),('y',1),('y',2)], [('y',3),('x',1),('x',2)])
BB144 = lambda: bb(12, 6, [('x',3),('y',1),('y',2)], [('y',3),('x',1),('x',2)])

def rref(M):
    M = M.copy() % 2; r = 0; piv = []
    for c in range(M.shape[1]):
        p = np.nonzero(M[r:, c])[0]
        if len(p) == 0: continue
        p = p[0] + r; M[[r, p]] = M[[p, r]]
        for i in np.nonzero(M[:, c])[0]:
            if i != r: M[i] ^= M[r]
        piv.append(c); r += 1
        if r == M.shape[0]: break
    return M[:r], piv
def rank(M): return len(rref(M)[1])
def nullspace(M):
    R, piv = rref(M); n = M.shape[1]; free = [c for c in range(n) if c not in piv]
    N = np.zeros((len(free), n), np.uint8)
    for k, f in enumerate(free):
        N[k, f] = 1
        for i, p in enumerate(piv): N[k, p] = R[i, f]
    return N
def logicals(Hx, Hz):
    """Z-type logicals (detect X errors): ker(Hx) mod row(Hz)."""
    K = nullspace(Hx); base = rref(Hz)[0]; L = []; cur = base
    for v in K:
        t = np.vstack([cur, v])
        if rank(t) > rank(cur): L.append(v); cur = t
    return np.array(L, np.uint8)

def feldman_rows(support, parity):
    """Feldman inequalities for sum_{j in support} z_j == parity mod 2: for each S with |S| != parity (mod 2):
       sum_S z - sum_{N\\S} z <= |S|-1."""
    rows = []
    for k in range(len(support) + 1):
        if k % 2 == parity: continue
        for S in itertools.combinations(support, k):
            Sset = set(S); coef = {j: (1 if j in Sset else -1) for j in support}
            rows.append((coef, k - 1))
    return rows

class FlipLP:
    """Variables: z (n), plus aux vars for cascading each logical row.  P(0, flip i) = {z in local polytope of
       Hz z = 0, L_i z = 1}.  Cost c (signed) on z.  Returns LP min."""
    def __init__(self, Hz, L, max_direct=8):
        self.Hz, self.L, self.n = Hz, L, Hz.shape[1]
        self.base = []
        for r in Hz: self.base += feldman_rows(list(np.nonzero(r)[0]), 0)
        self.max_direct = max_direct
    def _parity_rows(self, support, parity, nvar):
        """cascade: chain a = z0^z1, a2 = a^z2, ... (each 3-var Feldman, equivalent to Feldman on the full row)."""
        support = list(support)
        if len(support) <= self.max_direct: return feldman_rows(support, parity), nvar
        rows = []; acc = support[0]
        for j in support[1:-1]:
            a = nvar; nvar += 1
            rows += feldman_rows([acc, j, a], 0); acc = a
        rows += feldman_rows([acc, support[-1]], parity)
        return rows, nvar
    def build(self, i):
        rows, nvar = self._parity_rows(np.nonzero(self.L[i])[0], 1, self.n)
        allr = self.base + rows
        A = lil_matrix((len(allr), nvar)); b = np.empty(len(allr))
        for k, (coef, rhs) in enumerate(allr):
            for j, v in coef.items(): A[k, j] = v
            b[k] = rhs
        return csr_matrix(A), b, nvar
    def solve(self, i, c, integer=False, built=None):
        A, b, nvar = built if built is not None else self.build(i)
        cc = np.zeros(nvar); cc[:self.n] = c
        if integer:
            r = milp(cc, constraints=LinearConstraint(A, -np.inf, b), integrality=np.ones(nvar),
                     bounds=Bounds(0, 1), options={'disp': False})
            return r.fun, r.x
        r = linprog(cc, A_ub=A, b_ub=b, bounds=(0, 1), method='highs')
        assert r.status == 0, r.message
        return r.fun, r.x
