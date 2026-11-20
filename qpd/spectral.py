"""qpd.spectral: eigendecompositions for exact infinite-time averages, reduced by symmetry.

rho_inf = lim_T (1/T) int_0^T rho(t) dt = sum_E P_E rho_0 P_E, P_E the projector on the eigenspace of E: every
off-diagonal term carries exp(-i (E - E') t), whose time average vanishes (same for quasienergies mod 2 pi).

Which levels share an eigenspace (the definition every mode uses)
  Levels of different symmetry sectors (kicked-rotor parity; Bose-Hubbard A1, A2, E) are distinct eigenvalues.
  Sectors do not repel each other, but an exact crossing happens only at isolated parameter values. Their splitting
  can lie far below double precision (tunnelling between mirror-image islands: 90 cross-parity pairs closer than
  1e-14 at m = 30, K = 0.9), where no tolerance can decide, and merging pairs closer than a tolerance tau turns
  rho_inf into an average over times t << 1 / tau (before the tunnelling), a different quantity. So
    - levels of different sectors are never merged;
    - an exactly degenerate symmetry multiplet (the two partners of a Bose-Hubbard E level) is one eigenspace;
    - inside one sector, levels closer than the numerical resolution are merged: they cannot be told apart
      (counted and reported; rare, because levels of one sector repel).
  Resolution: for a normal matrix and a complete orthonormal set of eigenvector estimates X^, Hoffman-Wielandt pairs
  the true and computed eigenvalues one to one with sum |lam - lam~|^2 <= ||A X^ - X^ Lam~||_F^2. Computed vectors
  X are orthonormal only up to rounding. X^ = X (X^H X)^(-1/2) is orthonormal, spans the same space and lies within
  eta = ||X^H X - I|| of X (X has singular values sqrt(1 + e) with |e| <= eta, and |1 - sqrt(1 + e)| <= |e|), so its
  residual exceeds R = A X - X Lam~ by at most eta (||A|| + max |lam~|): pairing_radius, with eta measured
  (orthonormality_defect; for MRRR it is about 100 times that of divide and conquer). Computed values more than
  twice that radius apart belong to distinct eigenvalues. For k < n vectors (an interval of qpd.slicing), Kahan's
  theorem gives the same one-to-one pairing with 2-norms in place of Frobenius norms.

Eigenvector accuracy (sin_theta_bounds), Davis-Kahan: computed orthonormal vectors V_g with Rayleigh values mu_g and
residual R_g span a space within sin Theta <= ||R_g||_F / delta of the true eigenspace, if every other true
eigenvalue of the sector is at least delta from the mu_g; delta >= (gap to the other computed values) - ||R||_F
(the pairing above). For normal matrices the same holds with complex distances (quasienergies: chords).

kr_parity_eig        kicked rotor, N even (see its docstring): parity blocks formed directly from the kick and
                     the free propagator, and diagonalized in real arithmetic without the fold of a single
                     real symmetric function of a unitary.
bh_sector_blocks     three-site Bose-Hubbard ring: S3 symmetry sectors A1, A2 and E, all real symmetric.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, hstack

_U = np.finfo(np.float64).eps / 2


# ----------------------------------------------------------------------------------------------------------------
# Degeneracies and error bounds
# ----------------------------------------------------------------------------------------------------------------

def _chain(values: np.ndarray, resolution: float, periodic: bool) -> list[np.ndarray]:
    order = np.argsort(values, kind="stable")
    v = values[order]
    groups = np.split(order, np.flatnonzero(np.diff(v) > resolution) + 1)
    if periodic and len(groups) > 1 and (v[0] + 2.0 * math.pi - v[-1]) <= resolution:
        groups[0] = np.concatenate([groups.pop(), groups[0]])
    return groups


def degenerate_groups(values: np.ndarray, resolution: float, periodic: bool = False,
                      sectors: np.ndarray | None = None) -> list[np.ndarray]:
    """Index groups of levels closer than `resolution` (chained); periodic=True: phases on the circle.
    sectors: symmetry label of every level; levels of different sectors are never grouped (module docstring)."""
    values = np.asarray(values)
    if sectors is None:
        return _chain(values, resolution, periodic)
    sectors = np.asarray(sectors)
    out = []
    for lab in np.unique(sectors):
        idx = np.flatnonzero(sectors == lab)
        out += [idx[g] for g in _chain(values[idx], resolution, periodic)]
    out.sort(key=lambda g: (values[g].min(), g.min()))
    return out


def cross_sector_splittings(values: np.ndarray, sectors: np.ndarray, periodic: bool = False,
                            edges=(1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4)) -> dict[str, int]:
    """Diagnostic of tunnelling doublets: neighbouring levels (in sorted order) from different sectors, counted by
    their splitting; key '<1e-08' counts splittings in [previous edge, 1e-8)."""
    order = np.argsort(values, kind="stable")
    v, s = np.asarray(values)[order], np.asarray(sectors)[order]
    d = np.diff(v)
    cross = s[1:] != s[:-1]
    if periodic and v.size > 1:
        d = np.append(d, v[0] + 2.0 * math.pi - v[-1])
        cross = np.append(cross, s[0] != s[-1])
    out, lo = {}, 0.0
    for e in edges:
        out[f"<{e:.0e}"] = int(np.sum(cross & (d >= lo) & (d < e)))
        lo = e
    return out


def sin_theta_bounds(values: np.ndarray, residuals: np.ndarray, groups: list[np.ndarray],
                     sectors: np.ndarray | None = None, periodic: bool = False,
                     r_global: dict | None = None, edges: tuple | None = None) -> np.ndarray:
    """Davis-Kahan bound on sin Theta between each group's computed eigenspace and the true one (module docstring).
    Distances are |lam - lam'| for real values and chords |e^{i a} - e^{i b}| for phases (periodic=True).
    r_global: {sector: pairing radius of the sector (pairing_radius)}, needed when only part of a sector's levels is
    passed or the vectors are not exactly orthonormal (the shift of the neighbours depends on all computed vectors);
    default: ||R||_F of the residuals given, valid for exactly orthonormal vectors only.
    edges: (lo, hi) when the values given are all eigenvalues of each sector inside [lo, hi): a level without a
    neighbour inside is at least its distance to the edge from the next true eigenvalue.
    Returns one bound per group (1.0 where the gap does not exceed the residuals: no information)."""
    values = np.asarray(values, np.float64)
    residuals = np.asarray(residuals, np.float64)
    sectors = np.zeros(values.size, np.int64) if sectors is None else np.asarray(sectors)
    gid = np.empty(values.size, np.int64)
    for k, g in enumerate(groups):
        gid[g] = k
    sizes = np.array([g.size for g in groups])
    res2 = np.bincount(gid, weights=residuals ** 2, minlength=len(groups))
    out = np.ones(len(groups))
    for lab in np.unique(sectors):
        idx = np.flatnonzero(sectors == lab)
        order = idx[np.argsort(values[idx], kind="stable")]
        if periodic and order.size > 1:                               # start the circle at a group boundary
            cut = np.flatnonzero(gid[order] != np.roll(gid[order], 1))
            order = np.roll(order, -int(cut[0])) if cut.size else order
        v, gs = values[order], gid[order]
        start = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])      # runs of one group in sorted order
        run_g = gs[start]
        if np.unique(run_g).size != run_g.size:
            raise ValueError("a degenerate group is not a run of consecutive levels of its sector")
        lo, hi = start, np.r_[start[1:], order.size] - 1
        n = order.size
        if periodic:
            dist = lambda a, b: 2.0 * np.abs(np.sin(0.5 * (a - b)))
            below = np.where(n > sizes[run_g], dist(v[lo], v[(lo - 1) % n]), np.inf)
            above = np.where(n > sizes[run_g], dist(v[(hi + 1) % n], v[hi]), np.inf)
        else:
            e_lo, e_hi = edges if edges is not None else (-np.inf, np.inf)
            below = np.where(lo > 0, v[lo] - v[np.maximum(lo - 1, 0)], v[lo] - e_lo)
            above = np.where(hi + 1 < n, v[np.minimum(hi + 1, n - 1)] - v[hi], e_hi - v[hi])
        gap = np.minimum(below, above)
        r_f = r_global[lab] if r_global is not None else math.sqrt(math.fsum(residuals[idx] ** 2))
        delta = gap - r_f                                             # true neighbours move by <= the radius
        bound = np.where(delta > 0, np.sqrt(res2[run_g]) / np.where(delta > 0, delta, 1.0), 1.0)
        out[run_g] = np.where(np.isinf(gap), 0.0, np.minimum(bound, 1.0))
    return out


def orthonormality_defect(X, block: int = 1024) -> float:
    """||X^H X - I||_F of the columns of X, accumulated over row blocks of X^H X (memory block x k, 2 n k^2 flops)."""
    k = X.shape[1]
    total = 0.0
    for s in range(0, k, block):
        G = X[:, s:s + block].conj().T @ X
        G[np.arange(G.shape[0]), np.arange(s, s + G.shape[0])] -= 1.0
        total += float(np.sum(np.abs(G) ** 2))
    return math.sqrt(total)


def pairing_radius(residual_norm: float, defect: float, a_norm: float, value_norm: float) -> float:
    """Distance within which computed and true eigenvalues pair one to one (module docstring): the residual norm of
    the computed vectors plus defect * (||A|| + max |value|), which bounds what orthonormalizing them adds to it.
    Frobenius norms for a complete set of vectors (Hoffman-Wielandt), 2-norms for part of a spectrum (Kahan)."""
    return residual_norm + defect * (a_norm + value_norm)


def smoothing_l1_norm(span: int) -> float:
    """l1 operator norm of MATLAB smooth(., span) (shrinking windows at the ends): an entry j < half is inside the
    windows i = j .. half of widths 2i + 1, so its weights sum to at most 1 + sum_{i <= half} 1 / (2i + 1)."""
    span = span if span % 2 == 1 else span - 1
    half = (span - 1) // 2
    return 1.0 + math.fsum(1.0 / (2 * i + 1) for i in range(half + 1))


# ----------------------------------------------------------------------------------------------------------------
# Dense symmetric eigensolvers
# ----------------------------------------------------------------------------------------------------------------

# n^2 matrix entries held at the peak by each route of _eigh, the matrix itself included (eigh_driver)
EIGH_PEAK = {"evd": 3, "evd64": 3, "evd64np": 5, "evr": 2}
EIGH_LABEL = {"evd": "syevd", "evd64": "syevd (64-bit LAPACK integers, in place)",
              "evd64np": "syevd (64-bit LAPACK integers, numpy.linalg)", "evr": "syevr (MRRR)"}


def _evd_workspace(n: int, complex_: bool) -> int:
    """Largest workspace that LAPACK's divide and conquer driver needs with eigenvectors (LAPACK documentation:
    dsyevd LWORK >= 1 + 6n + 2n^2; zheevd LRWORK >= 1 + 5n + 2n^2, its LWORK 2n + n^2 and LIWORK 3 + 5n are smaller)."""
    return 1 + (5 if complex_ else 6) * n + 2 * n * n


def numpy_lapack_ilp64() -> bool:
    """True when numpy.linalg's LAPACK uses 64-bit integers (the OpenBLAS of NumPy's wheels is built USE64BITINT)."""
    try:
        conf = np.__config__.CONFIG["Build Dependencies"]["lapack"]
    except (AttributeError, KeyError, TypeError):
        return False
    return "USE64BITINT" in str(conf.get("openblas configuration", ""))


@functools.lru_cache(maxsize=1)
def _ilp64_dsyevd():
    """dsyevd of the 64-bit-integer OpenBLAS that NumPy's wheels bundle (libscipy_openblas64_, symbol
    scipy_dsyevd_64_) as a ctypes function, or None where there is none (then numpy.linalg.eigh)."""
    if not numpy_lapack_ilp64():
        return None
    import ctypes
    import glob
    import os
    libs = os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs", "libscipy_openblas64_*.so*")
    for path in sorted(glob.glob(libs)):
        try:
            f = ctypes.CDLL(path).scipy_dsyevd_64_
        except (OSError, AttributeError):
            continue
        i64 = ctypes.POINTER(ctypes.c_int64)
        f.restype = None                     # Fortran: JOBZ, UPLO, N, A, LDA, W, WORK, LWORK, IWORK, LIWORK, INFO
        f.argtypes = [ctypes.c_char_p, ctypes.c_char_p, i64, ctypes.c_void_p, i64, ctypes.c_void_p, ctypes.c_void_p,
                      i64, ctypes.c_void_p, i64, i64, ctypes.c_size_t, ctypes.c_size_t]   # + lengths of JOBZ, UPLO
        return f
    return None


def _dsyevd64_inplace(A):
    """Divide and conquer with 64-bit LAPACK integers on a contiguous real symmetric A, overwritten by the
    eigenvectors: 3 n^2 doubles at the peak (A and the 1 + 6n + 2n^2 workspace). LAPACK reads the buffer column
    by column, so a row-major A is seen as its transpose; the same logical triangle as SciPy and NumPy (the lower
    one) is read, and the eigenvectors, written column by column, are the columns of the transposed view."""
    import ctypes
    n = A.shape[0]
    w = np.empty(n)
    work = np.empty(_evd_workspace(n, False))
    iwork = np.empty(3 + 5 * n, np.int64)
    info = ctypes.c_int64(0)
    ref = lambda x: ctypes.byref(ctypes.c_int64(x))
    _ilp64_dsyevd()(b"V", b"U" if A.flags.c_contiguous else b"L", ref(n), A.ctypes.data, ref(n), w.ctypes.data,
                    work.ctypes.data, ref(work.size), iwork.ctypes.data, ref(iwork.size), ctypes.byref(info), 1, 1)
    if info.value != 0:
        raise np.linalg.LinAlgError(f"64-bit dsyevd returned INFO = {info.value}")
    return w, (A.T if A.flags.c_contiguous else A)


def eigh_driver(n: int, dtype=np.float64, lean: bool = False) -> str:
    """The route _eigh takes for an n x n real symmetric / Hermitian matrix on the CPU:
      'evd'     divide and conquer (SciPy ?syevd / ?heevd, A overwritten), while its workspace size fits the integers
                of SciPy's LAPACK. With 32-bit integers (SciPy's wheels) LAPACK computes 1 + 6n + 2n^2 in 32 bits,
                which wraps for n >= 32767: it then reports a small workspace, SciPy allocates that and ?syevd writes
                past its end (a segmentation fault, observed at n = 32,769, 39,123 and 50,388);
      'evd64'   the same divide and conquer, called in place in the 64-bit-integer LAPACK of NumPy's wheels (real
                matrices): as much memory as 'evd';
      'evd64np' the same through numpy.linalg.eigh where that direct call is not available (or for complex
                matrices): it keeps A and copies it, EIGH_PEAK n^2 entries at the peak;
      'evr'     MRRR (SciPy ?syevr / ?heevr): O(n) workspace, for lean=True or when none of the above applies. Its
                eigenvectors are far less orthogonal (measured defect 1.1e-8 against 2.5e-12 for divide and conquer
                at n ~ 6e4); the bounds include the measured defect (pairing_radius), which widens tau."""
    if lean:
        return "evr"
    from scipy.linalg import get_lapack_funcs
    complex_ = bool(np.issubdtype(np.dtype(dtype), np.complexfloating))
    evd = get_lapack_funcs("heevd" if complex_ else "syevd", dtype=dtype)
    if _evd_workspace(n, complex_) <= np.iinfo(evd.int_dtype).max:
        return "evd"
    if np.dtype(dtype) == np.float64 and _ilp64_dsyevd() is not None:
        return "evd64"
    return "evd64np" if numpy_lapack_ilp64() else "evr"


def _eigh(A, xp=np, overwrite: bool = False, lean: bool = False):
    """All eigenpairs of a real symmetric / Hermitian dense matrix, by the route of eigh_driver (cuSOLVER when xp is
    cupy). overwrite lets the SciPy and in-place routes destroy A."""
    if xp is not np:
        return xp.linalg.eigh(A)
    driver = eigh_driver(A.shape[0], A.dtype, lean)
    if driver == "evd64":
        contiguous = A.flags.c_contiguous or A.flags.f_contiguous
        return _dsyevd64_inplace(A if overwrite and contiguous else np.array(A, order="F"))
    if driver == "evd64np":
        return np.linalg.eigh(A)
    from scipy.linalg import eigh
    return eigh(A, driver=driver, overwrite_a=overwrite, check_finite=False)


def dense_hermitian_eig(H, xp=np, lean: bool = False):
    """All eigenpairs of a Hermitian matrix (sparse or dense) by LAPACK (or cuSOLVER when xp is cupy). Returns
    (eigenvalues ascending, eigenvectors as numpy, residual norms)."""
    A = H.toarray() if hasattr(H, "toarray") else np.array(H)
    e, v = (_to_numpy(x) for x in _eigh(xp.asarray(A), xp, overwrite=True, lean=lean))
    del A
    res = np.empty(e.size)
    for s in range(0, e.size, 2048):
        blk = slice(s, s + 2048)
        res[blk] = np.linalg.norm(H @ v[:, blk] - v[:, blk] * e[None, blk], axis=0)
    return e, v, res


def _to_numpy(a):
    return a.get() if hasattr(a, "get") else a


# ----------------------------------------------------------------------------------------------------------------
# Kicked rotor
# ----------------------------------------------------------------------------------------------------------------

def kr_parity_bases(N: int):
    """Real orthonormal parity bases (N even) as (index, partner, weight, partner weight): basis vector a is
    w_a e_{i_a} + q_a e_{p_a}. Even: e_0, e_{N/2}, (e_j + e_{N-j})/sqrt2; odd: (e_j - e_{N-j})/sqrt2; 1 <= j < N/2."""
    j = np.arange(1, N // 2)
    r = 1.0 / math.sqrt(2.0)
    even = (np.concatenate([[0, N // 2], j]), np.concatenate([[0, N // 2], N - j]),
            np.concatenate([[1.0, 1.0], np.full(j.size, r)]), np.concatenate([[0.0, 0.0], np.full(j.size, r)]))
    odd = (j, N - j, np.full(j.size, r), np.full(j.size, -r))
    return even, odd


def kr_embed(O: np.ndarray, basis, N: int) -> np.ndarray:
    """Parity-basis coordinates (n x b) -> position-basis vectors (N x b). Within i, and within p, indices are
    distinct, so buffered fancy-index addition is exact (the partner weight of e_0 and e_{N/2} is zero)."""
    i, p, w, q = basis
    X = np.zeros((N,) + O.shape[1:], dtype=O.dtype)
    X[i] += w.reshape((-1,) + (1,) * (O.ndim - 1)) * O
    X[p] += q.reshape((-1,) + (1,) * (O.ndim - 1)) * O
    return X


class KRParityBlock:
    """One parity block M of the symmetrized Floquet operator Us = D_h G D_h (see kr_parity_eig)."""

    def __init__(self, N: int, h: np.ndarray, free: np.ndarray, basis, label: str):
        self.N, self.h, self.free, self.basis, self.label = N, h, free, basis, label
        g = np.fft.ifft(free)                           # first column of the circulant G = F^-1 D_free F
        self.g = 0.5 * (g + g[(-np.arange(N)) % N])     # g_-d = g_d exactly, so the formed block is symmetric
        i, p, w, q = basis
        self.n = i.size

    def dense(self, phase: complex = 1.0, part: str = "imag", rows: int | None = None) -> np.ndarray:
        """Real symmetric part ('real' or 'imag') of phase * M, formed entry by entry:
        M_ac = h_a h_c [(w_a w_c + q_a q_c) g_(a-c) + (w_a q_c + q_a w_c) g_(a+c)] (indices mod N).
        Symmetric up to the last bit (vectorized complex products may round mirror entries differently); eigh
        reads one triangle, and the eigenpairs are checked against the FFT-applied operator anyway.
        Memory: the n x n result plus row blocks of about 2^22 entries."""
        i, p, w, q = self.basis
        n, N = self.n, self.N
        hc = self.h[i]
        out = np.empty((n, n))
        rows = rows or max(1, int(2 ** 22 // max(n, 1)))
        for s in range(0, n, rows):
            a = slice(s, min(s + rows, n))
            ia = i[a][:, None]
            Mb = (self.h[i[a]][:, None] * hc[None, :]) * (
                (w[a][:, None] * w[None, :] + q[a][:, None] * q[None, :]) * self.g[(ia - i[None, :]) % N]
                + (w[a][:, None] * q[None, :] + q[a][:, None] * w[None, :]) * self.g[(ia + i[None, :]) % N])
            out[a] = (phase * Mb).imag if part == "imag" else (phase * Mb).real
        return out

    def apply(self, O: np.ndarray) -> np.ndarray:
        """M @ O for parity-basis columns O (n x b), through FFTs on the position grid (independent of `dense`)."""
        i, p, w, q = self.basis
        X = kr_embed(np.asarray(O, np.complex128), self.basis, self.N)
        Y = self.h[:, None] * np.fft.ifft(self.free[:, None] * np.fft.fft(self.h[:, None] * X, axis=0), axis=0)
        return w[:, None] * Y[i] + q[:, None] * Y[p]


def _rayleigh(block: KRParityBlock, O: np.ndarray, cols: int = 1024):
    lam = np.empty(O.shape[1], np.complex128)
    res = np.empty(O.shape[1])
    for s in range(0, O.shape[1], cols):
        c = slice(s, s + cols)
        MO = block.apply(O[:, c])
        lam[c] = np.einsum("ij,ij->j", O[:, c], MO)
        res[c] = np.linalg.norm(MO - O[:, c] * lam[None, c], axis=0)
    return lam, res


def _split_unitary_eig(block: KRParityBlock, phi: float, xp=np, lean: bool = False, cols: int = 1024):
    """Real orthogonal eigenvectors of the complex symmetric unitary block M (kr_parity_eig, steps 1 and 2).
    eigh returns ascending values, so each half circle is a contiguous column range of Q, rotated in place."""
    s, Q = (_to_numpy(x) for x in _eigh(xp.asarray(block.dense(np.exp(-1j * phi), "imag")), xp, overwrite=True,
                                         lean=lean))
    Q = np.asarray(Q, order="F")
    k = int(np.searchsorted(s, 0.0))
    for half in (slice(0, k), slice(k, Q.shape[1])):
        Qh = Q[:, half]
        nh = Qh.shape[1]
        if nh == 0:
            continue
        T = np.empty((nh, nh))
        for st in range(0, nh, cols):
            c = slice(st, st + cols)
            T[:, c] = Qh.T @ (np.exp(-1j * phi) * block.apply(Qh[:, c])).real
        _, R = (_to_numpy(x) for x in _eigh(xp.asarray(0.5 * (T + T.T)), xp, overwrite=True, lean=lean))
        del T
        Q[:, half] = Qh @ R
        del R
    lam, res = _rayleigh(block, Q)
    return lam, Q, res


KR_SPLIT_ANGLES = (0.3 * math.pi + 0.123, 1.1 * math.pi + 0.0457, 1.7 * math.pi + 0.0811)


def kr_parity_eig(N: int, kick_half: np.ndarray, free: np.ndarray, residual_limit: float | None = None, xp=np,
                  lean: bool = False, max_residual: float = 1e-8, trace: list | None = None):
    """Eigenpairs of both parity blocks of the kicked-rotor Floquet operator, N even.

    Us = D_h G D_h with h = kick_half and G = F^-1 D_free F (circulant, first column g = ifft(free)); both step
    orders give this Us, and U = D_h* Us D_h (kick first) or D_h Us D_h* (free first). g_(-d) = g_d, so Us is complex
    symmetric (time reversal) and commutes with parity j -> -j. A parity block M is complex symmetric and unitary,
    so A = Re M and B = Im M are real symmetric and commute (M M^H = I gives AB = BA): one real orthogonal matrix
    diagonalizes M. A single real symmetric function of M cannot do it reliably: it maps the unit circle 2 to 1
    (cos t + g sin t takes each value twice) and mixes the mirror-image eigenvalues it brings together; the worst
    residual of eigh(A + g B) grows like n^2 u (6e-10 at n = 1153). Instead:
      1. eigh of Im(e^{-i phi} M) (eigenvalues sin(t - phi)): its eigenspaces for positive and for negative
         values are the invariant subspaces of the two half circles;
      2. in each half, eigh of Re(e^{-i phi} M) restricted to it (eigenvalues cos(t - phi), one to one on a half
         circle), so neighbouring quasienergies stay apart. Residuals are then about u / |sin(t - phi)|.
    Step 2 uses M applied by FFTs; eigenvalues are Rayleigh quotients and residuals ||M o - lam o|| are evaluated
    the same way, against the operator rather than the formed block. Returns [(label, lam, O, residuals, basis)]
    for the even and the odd block.

    Split angle. The worst residual of an angle comes from the quasienergy nearest the cuts phi and phi + pi: about
    C u / d at distance d. Measured worst residuals are 1.2-18 n u for blocks of n = 1153 to 73729 levels (m = 48
    to 384), so C is about 10. With n quasienergies spread over the circle, one lies within d of either cut with
    probability about 2 n d / pi, so an angle's worst residual exceeds L n u with probability about 2 C / (pi L).
    A fixed limit falls below the typical worst residual as n grows (1e-10 = 12 n u at m = 384: about half the
    angles fail it, and all three did after 33 hours). Default residual_limit = 64 n u, passed by about 90% of
    angles. Angles are tried in turn until one passes. If none does, the angle with the smallest worst residual is
    computed again and kept when its worst residual is at most max_residual (1e-8 keeps tau below about 1e-3 of
    the mean level spacing for m <= 512); otherwise RuntimeError. The residuals go into the pairing radius and the
    Davis-Kahan bounds (quantum_physical_distance._kr_long_time_cells), so the angle decides how tight the
    certificates are, never whether they hold. trace (a list, or a callable) receives one dict per decomposition
    computed.
    """
    if N % 2:
        raise ValueError("parity blocks need an even N")
    note = (lambda d: None) if trace is None else (trace if callable(trace) else trace.append)
    out = []
    for label, basis in zip(("even", "odd"), kr_parity_bases(N)):
        block = KRParityBlock(N, kick_half, free, basis, label)
        limit = float(64.0 * block.n * _U) if residual_limit is None else float(residual_limit)
        best = None
        for phi in KR_SPLIT_ANGLES:
            lam, O, res = _split_unitary_eig(block, phi, xp, lean)
            worst = float(res.max()) if res.size else 0.0
            note({"block": label, "n": block.n, "split_angle": phi, "max_residual": worst, "limit": limit,
                  "accepted": bool(worst <= limit)})
            if worst <= limit:
                break
            if best is None or worst < best[1]:
                best = (phi, worst)
            del lam, O, res                             # an n x n matrix: never keep two
        else:
            phi = best[0]
            if best[1] > max_residual:
                raise RuntimeError(f"kicked-rotor {label} block: smallest worst residual {best[1]:.1e} of "
                                   f"{len(KR_SPLIT_ANGLES)} split angles exceeds {max_residual:.0e}")
            lam, O, res = _split_unitary_eig(block, phi, xp, lean)
            worst = float(res.max()) if res.size else 0.0
            note({"block": label, "n": block.n, "split_angle": phi, "max_residual": worst, "limit": max_residual,
                  "accepted": bool(worst <= max_residual)})
            if worst > max_residual:
                raise RuntimeError(f"kicked-rotor {label} block: residual {worst:.1e} on recomputing the best split "
                                   f"angle exceeds {max_residual:.0e}")
        out.append((label, lam, O, res, basis))
    return out


# ----------------------------------------------------------------------------------------------------------------
# Three-site Bose-Hubbard ring
# ----------------------------------------------------------------------------------------------------------------

def _sector_bases(occ: np.ndarray):
    """Orthonormal sparse bases (Fock x sector) of the symmetry sectors A1, A2 (real) and E (complex, see below).

    occ: (3, D) occupations of the Fock basis. The cyclic shift C maps (n1, n2, n3) -> (n3, n1, n2); |r, k> =
    3^(-1/2) sum_s w^(-k s) |C^s r> with w = exp(2 pi i / 3) satisfies C |r, k> = w^k |r, k>. Orbits of size 1
    exist only for k = 0. On k = 0 the reflection S: (n1, n2, n3) -> (n2, n1, n3) permutes the orbit states, so an
    orbit mapped to itself gives an A1 vector and a pair of orbits O != S O gives (O +- S O)/sqrt2.

    E (k = 1): Theta = S K (K complex conjugation) is antiunitary, Theta^2 = 1, commutes with the real H, and maps
    k = 1 to itself (S C S = C^-1). Theta |r, 1> = w^t |r~, 1> where S r = C^t r~ and r~ is the representative of
    the orbit of S r. A Theta-invariant orthonormal basis: e^{i pi t / 3} |r, 1> if r~ = r, otherwise
    (|r, 1> + w^t |r~, 1>)/sqrt2 and i (|r, 1> - w^t |r~, 1>)/sqrt2. In it <a|H|b> = <Theta a|Theta H b>* is real.
    """
    D = occ.shape[1]
    N = int(occ[:, 0].sum())
    key = lambda o: (o[0] * (N + 1) + o[1]).astype(np.int64)   # n3 is fixed by n1 + n2 + n3 = N
    order = np.argsort(key(occ))
    sk = key(occ)[order]

    def index(o):
        pos = np.searchsorted(sk, key(o))
        return order[pos]

    shifts = [occ, occ[[2, 0, 1]], occ[[1, 2, 0]]]                    # C^0, C^1, C^2 applied to every state
    idx = np.stack([index(s) for s in shifts])                       # (3, D): Fock index of C^s |state>
    rep = idx.min(axis=0)                                            # orbit representative = smallest index
    reps, orbit_of = np.unique(rep, return_inverse=True)
    size = np.where(idx[1, reps] == reps, 1, 3)                      # C r = r only when n1 = n2 = n3
    n_orb = reps.size

    # k = 0: uniform superposition over each orbit (columns = orbits)
    rows0 = np.concatenate([idx[s, reps] for s in range(3)])
    cols0 = np.tile(np.arange(n_orb), 3)
    vals0 = np.repeat(1.0, rows0.size)
    B0 = csr_matrix((vals0, (rows0, cols0)), shape=(D, n_orb))       # sums duplicates for size-1 orbits
    B0 = B0.multiply(1.0 / np.sqrt(np.asarray(B0.multiply(B0).sum(axis=0)).ravel())[None, :]).tocsc()

    refl_state = index(occ[[1, 0, 2]])
    refl_orbit = orbit_of[refl_state[reps]]
    fixed = np.flatnonzero(refl_orbit == np.arange(n_orb))
    pairs = np.flatnonzero(refl_orbit > np.arange(n_orb))
    r = 1.0 / math.sqrt(2.0)
    a1_cols = [B0[:, fixed]] + ([(B0[:, pairs] + B0[:, refl_orbit[pairs]]) * r] if pairs.size else [])
    A1 = hstack(a1_cols, format="csc")
    A2 = ((B0[:, pairs] - B0[:, refl_orbit[pairs]]) * r).tocsc()

    # k = 1 on orbits of size 3, then the Theta-invariant combinations
    big = reps[size == 3]
    w = np.exp(2j * math.pi / 3)
    rows1 = np.concatenate([idx[s, big] for s in range(3)])
    cols1 = np.tile(np.arange(big.size), 3)
    vals1 = np.concatenate([np.full(big.size, w ** (-s)) for s in range(3)]) / math.sqrt(3.0)
    K1 = csr_matrix((vals1, (rows1, cols1)), shape=(D, big.size)).tocsc()
    s_r = refl_state[big]                                            # Fock index of S r
    r_t = reps[orbit_of[s_r]]                                        # representative of its orbit
    t = np.argmax(idx[:, r_t] == s_r[None, :], axis=0)               # S r = C^t r~
    col_t = np.searchsorted(big, r_t)
    self_ = np.flatnonzero(col_t == np.arange(big.size))
    first = np.flatnonzero(col_t > np.arange(big.size))
    phase = w ** t
    rr = [self_, first, col_t[first], first, col_t[first]]
    cc = [np.arange(self_.size), self_.size + 2 * np.arange(first.size), self_.size + 2 * np.arange(first.size),
          self_.size + 2 * np.arange(first.size) + 1, self_.size + 2 * np.arange(first.size) + 1]
    vv = [np.exp(1j * math.pi * t[self_] / 3.0), np.full(first.size, r + 0j), r * phase[first],
          np.full(first.size, 1j * r), -1j * r * phase[first]]
    T = csc_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(big.size, big.size))
    return A1, A2, (K1 @ T).tocsc()


def bh_sector_blocks(H, occ: np.ndarray):
    """[(label, B, Hs)]: sector basis B (Fock x sector; complex for E) and the real symmetric sparse block
    Hs = Re(B^H H B) for A1, A2, E. The imaginary part of the E block is checked to be rounding only."""
    out = []
    for label, B in zip(("A1", "A2", "E"), _sector_bases(occ)):
        if B.shape[1] == 0:
            continue
        Hb = (B.conj().T @ (H @ B)).tocsr()
        if np.iscomplexobj(Hb.data):
            scale = max(1.0, float(np.abs(Hb.data).max()))
            if Hb.data.size and float(np.abs(Hb.data.imag).max()) > 1e-12 * scale:
                raise RuntimeError(f"Bose-Hubbard {label} block is not real: the Theta basis is wrong")
            Hb = csr_matrix((Hb.data.real, Hb.indices, Hb.indptr), shape=Hb.shape)
        Hb = (0.5 * (Hb + Hb.T)).tocsr()
        Hb.eliminate_zeros()
        out.append((label, B, Hb))
    return out


def bh_symmetric_eig(H, occ: np.ndarray, xp=np, lean: bool = False):
    """All eigenpairs of the Bose-Hubbard H (sparse, Fock basis with occupations occ) through the symmetry sectors.
    Returns (energies ascending, real orthonormal eigenvectors (D x D), residual norms, sector label of each level).
    An E level is the exactly degenerate pair sqrt2 Re z, sqrt2 Im z of its k = 1 eigenvector z. For large D use
    the sector blocks directly (qpd.longtime) instead of this D x D matrix."""
    D = H.shape[0]
    energies, vectors, labels = [], [], []
    for label, B, Hb in bh_sector_blocks(H, occ):
        e, v = (_to_numpy(x) for x in _eigh(xp.asarray(Hb.toarray()), xp, overwrite=True, lean=lean))
        z = B @ v
        if label == "E":
            energies += [e, e]
            vectors += [math.sqrt(2.0) * z.real, math.sqrt(2.0) * z.imag]
            labels += [label] * (2 * e.size)
        else:
            energies.append(e)
            vectors.append(np.asarray(z.real if np.iscomplexobj(z) else z))
            labels += [label] * e.size
    E = np.concatenate(energies)
    V = np.hstack(vectors)
    if V.shape[1] != D:
        raise RuntimeError(f"symmetry sectors hold {V.shape[1]} states, expected {D}")
    order = np.argsort(E, kind="stable")
    E, V = E[order], V[:, order]
    res = np.linalg.norm(H @ V - V * E[None, :], axis=0)
    return E, V, res, np.asarray(labels)[order]
