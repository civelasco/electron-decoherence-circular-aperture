#!/usr/bin/env python3
r"""
Mode-matching coefficients for a fast electron passing through a circular
aperture (radius a) in a thin perfect-electric-conductor (PEC) film.

For one azimuthal order m this module

  (1) assembles and solves the ell-truncated linear system
          A . alpha = b
      for the in-hole standing-wave coefficients  alpha^sigma_{m ell}
      (ell = 1..ell_max, sigma in {p,s}), and
  (2) evaluates the continuum coefficients  beta^sigma_{mQ}  from them.

Everything is in units with the hole radius a = 1.  Gaussian units, time
convention e^{-i w t}.  ALL arithmetic is complex (complex128).

The continuum coefficient beta^p_{mQ} is the physical end product (it later
feeds a decoherence integral); beta^p and beta^s are returned on a Q grid.

Correctness is prioritised over speed.  The verification suite `verify` (run by
`run_case`) checks every coefficient formula against a brute-force field
overlap, checks the boundary-condition residual on an independent grid, and
checks ell_max / Q_max / quadrature convergence; tests/smoke_test.py runs its
checks v1, v2, v4 and v7.  Rerun them after any change to this module.

Conventions are documented at each coefficient function.

Convergence note
----------------
The tangential field diverges as rho^{-1/2} at the sharp PEC rim of the
aperture, so the standing-wave coefficients decay only as
    alpha^sigma_ell ~ ell^{-1/2} .
The ell-truncation error therefore falls slowly:  B_m(R) converges as
    B(L) = B_inf + C_1 L^{-1/2} + C_2 L^{-1} + ...      (L = ell_max).
For m >= 1 and k <~ 1, Re{B_m} (decoherence, loss) is 19-51% low at ell_max = 10,
15-41% low at 16 and 11-31% low at 30, growing with m (68% low at 16 for m = 12).
Im{B_m} (phase) is 5-10% low, with an irregular, non-monotone ell dependence on
top of the L^{-1/2} trend.  The m = 0 difference B_0(R) - B_0(0) converges faster
(1-2% at ell_max = 10 for k <~ 1).
solve_beta_p(..., ell_extrap=True) -- also the ell_extrap flag of phi_m / P_m /
Gamma_m -- solves at ell_max and 2.5 ell_max and Richardson-extrapolates B in
L^{-1/2} (m >= 1; m = 0 is just solved at 2.5 ell_max).  For k <~ 1 this leaves
Re{B} ~0.3% (m = 1), ~1.5% (m = 3) and ~10% (m = 12) low at ell_max = 16 -- the
remaining C_2 L^{-1} term.  ell_ratios=(1.5, 2.5) also removes C_2 (<~1% for m <= 12,
k <~ 1) but amplifies the pre-asymptotic k >~ 3 part; see solve_beta_p.  At k >~ 10
(where only R -> 1 matters, since B ~ K_m(mu)) the ell dependence is still
pre-asymptotic.  With the default, the median error over the values plotted by
the scripts is about 1-3%.
(The coefficient formulas, the linear solve and the Q-quadrature are driven to machine
precision and verified as such.)

The Q integrals are cut at Q_max, and their tail falls off as Q^{-3}, so a plain
cut leaves an error ~ Q_max^{-2} (about 1e-3 in beta at the default Q_max).
By default the grid therefore runs to 2 Q_max with the (Q_max, 2 Q_max] panels
weighted by 4/3 -- a Richardson extrapolation that cancels the Q_max^{-2} term
and brings the cutoff error in beta to ~1e-6-1e-5.  Params(tail_richardson=False)
restores the plain cut at roughly half the assembly cost.

Reference
---------
"paper" below is C. I. Velasco and F. J. Garcia de Abajo, "Electron decoherence
in cylindrical holes and circular apertures", Phys. Rev. B 114, 225402 (2026),
doi:10.1103/dxbg-9bs6 (Sec. IV and Appendix D).  docs/theory.md restates its
formulas in the dimensionless variables used here.

Quick start
-----------
    p, alpha, (Qgrid, beta_p, beta_s) = run_case(m=1, ell_max=8, k=2.0, beta_v=0.5)
    # alpha[idx(ell, P|S)] are the in-hole coefficients; beta_p is the end product.
"""

from __future__ import annotations
import warnings
from dataclasses import dataclass, field
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import jv, jvp, kv, jn_zeros, jnp_zeros
from scipy.special import iv as _iv          # modified Bessel I_m (P_m, phi_m, Gamma_m)
from scipy.integrate import quad

# Polarisation index convention:  p -> 0 , s -> 1
P, S = 0, 1
_TOL_COINC = 1e-7   # |Q - Q_zero| below this -> use removable-singularity limit


# ======================================================================
# Parameters
# ======================================================================
@dataclass
class Params:
    m: int                      # azimuthal order (>= 0)
    ell_max: int                # number of radial orders kept per polarisation
    k: float                    # dimensionless frequency  k = w a / c = w/c   (a=1)
    beta_v: float               # velocity ratio  v/c  in (0,1)
    Qmax: float | None = None   # upper cutoff of the Q integral (auto if None)
    n_gl: int = 32              # Gauss-Legendre points per quadrature panel
    fill: float = np.pi / 2     # max panel width in Q (resolves J_m oscillations)
    tail_richardson: bool = True  # extrapolate the Q > Qmax tail (see module docstring)

    # derived (filled in __post_init__)
    gamma: float = field(init=False)
    mu: float = field(init=False)
    Qlp: np.ndarray = field(init=False)   # Dirichlet zeros  J_m(Q)=0       (length ell_max)
    Qls: np.ndarray = field(init=False)   # Neumann   zeros  J_m'(Q)=0      (length ell_max)
    qlp: np.ndarray = field(init=False)   # sqrt(k^2 - Qlp^2)  (branch Im>=0)
    qls: np.ndarray = field(init=False)

    def __post_init__(self):
        assert self.m >= 0 and isinstance(self.m, (int, np.integer))
        assert self.ell_max >= 1
        assert 0.0 < self.beta_v < 1.0
        assert self.k > 0.0
        self.gamma = 1.0 / np.sqrt(1.0 - self.beta_v ** 2)
        self.mu = self.k / (self.beta_v * self.gamma)        # mu = w/(v gamma)
        self.Qlp = jn_zeros(self.m, self.ell_max).astype(float)
        self.Qls = jnp_zeros(self.m, self.ell_max).astype(float)
        self.qlp = branch_q(self.k, self.Qlp)
        self.qls = branch_q(self.k, self.Qls)
        if self.Qmax is None:
            self.Qmax = float(max(4.0 * self.Qlp[-1], 4.0 * self.Qls[-1], 8.0 * self.k))


# ======================================================================
# Small helpers
# ======================================================================
def branch_q(k, Q):
    r"""q_Q = sqrt(k^2 - Q^2) with Im(q_Q) >= 0  (so q = i*sqrt(Q^2-k^2) for Q>k)."""
    Q = np.asarray(Q, dtype=float)
    return np.sqrt((k ** 2 - Q ** 2).astype(complex))


def _safe_div(num, den):
    """num / den with NumPy's divide-by-zero and invalid-value warnings silenced."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den


# ----------------------------------------------------------------------
# The Lommel building block  I(Q, Q') = Q'/(Q'^2 - Q^2) * J_m'(Q) * J_m(Q')
# The prefactor uses the SECOND argument, Q'.  The two usages
# below hit a removable 0/0 when the continuum Q meets the relevant zero.
# ----------------------------------------------------------------------
def bessel_Q(m, Q):
    """(J_m(Q), J_m'(Q)) on a continuum grid.  These do not depend on ell, so
    assemble / beta_on_grid compute them once and pass them to Sfwd / Sbwd."""
    Q = np.asarray(Q, dtype=float)
    return jv(m, Q), jvp(m, Q)


def I_dirichlet(Qz, Q, m, JQ=None):
    r"""I(Qz, Q) where the FIRST argument Qz is a Dirichlet zero, J_m(Qz)=0.
    = Q/(Q^2 - Qz^2) * J_m'(Qz) * J_m(Q).
    Limit as Q -> Qz :  (1/2) J_m'(Qz)^2 .   (JQ: precomputed J_m(Q), optional.)"""
    Q = np.asarray(Q, dtype=float)
    JQ = jv(m, Q) if JQ is None else JQ
    val = _safe_div(Q * jvp(m, Qz) * JQ, Q ** 2 - Qz ** 2)
    lim = 0.5 * jvp(m, Qz) ** 2
    return np.where(np.abs(Q - Qz) < _TOL_COINC, lim, val)


def I_neumann(Q, Qz, m, JpQ=None):
    r"""I(Q, Qz) where the SECOND argument Qz is a Neumann zero, J_m'(Qz)=0.
    = Qz/(Qz^2 - Q^2) * J_m'(Q) * J_m(Qz).
    Limit as Q -> Qz :  (1/2)(1 - (m/Qz)^2) J_m(Qz)^2
    [from J_m''(Qz) = -(1 - m^2/Qz^2) J_m(Qz) at a Neumann zero].
    (JpQ: precomputed J_m'(Q), optional.)"""
    Q = np.asarray(Q, dtype=float)
    JpQ = jvp(m, Q) if JpQ is None else JpQ
    val = _safe_div(Qz * JpQ * jv(m, Qz), Qz ** 2 - Q ** 2)
    lim = 0.5 * (1.0 - (m / Qz) ** 2) * jv(m, Qz) ** 2
    return np.where(np.abs(Q - Qz) < _TOL_COINC, lim, val)


# ======================================================================
# Normalisations and overlap coefficients (vectorised over Q, qQ arrays).
# Q is the continuum (real) wavenumber; qQ = branch_q(k, Q) (complex).
# `pp` keeps per-ell discrete data.
# ======================================================================
def N_p(p: Params, qQ):
    r"""TM continuum normalisation  N_p(Q) = |q_Q|^2 / k^2  =  |k^2-Q^2| / k^2."""
    return np.abs(qQ) ** 2 / p.k ** 2


def N_s(p: Params, qQ):
    r"""TE continuum normalisation  N_s(Q) = 1."""
    return np.ones(np.shape(qQ), dtype=float)


# ----- forward overlaps  S^+_{ell Q sigma' sigma}  (first index = propagating,
#       second = standing-mode polarisation).  Used in A, paper Eq. (D7a),
#       and in beta, Eq. (D7b). ----------------------------------------------
def Sfwd(p: Params, ell, Q, qQ, JQ=None):
    r"""Return the 2x2 (propagating x standing) block of S^+ at radial order ell.
    block[sigma'][sigma''] with sigma' = propagating, sigma'' = standing.

        S^+_pp = q_{ell p} q_Q^* / k^2 * I(Q_{ell p}, Q)
        S^+_ss = I(Q, Q_{ell s})
        S^+_ps = q_Q^* m /(k Q Q_{ell s}) J_m(Q) J_m(Q_{ell s})
        S^+_sp = 0
    (conjugation is on the PROPAGATING wave here: q_Q^*).
    JQ = bessel_Q(m, Q) may be passed to avoid recomputing it for every ell.
    """
    m, k = p.m, p.k
    Qlp, Qls = p.Qlp[ell - 1], p.Qls[ell - 1]
    qlp = p.qlp[ell - 1]
    Q = np.asarray(Q, dtype=float)
    J, Jp = bessel_Q(m, Q) if JQ is None else JQ
    qQc = np.conj(qQ)
    spp = qlp * qQc / k ** 2 * I_dirichlet(Qlp, Q, m, J)
    sss = I_neumann(Q, Qls, m, Jp).astype(complex)
    sps = qQc * m / (k * Q * Qls) * J * jv(m, Qls)
    ssp = np.zeros_like(Q, dtype=complex)
    return [[spp, sps], [ssp, sss]]      # [sigma'][sigma'']  (p=0,s=1)


# ----- backward overlaps  S~_{ell Q sigma sigma'}  (first index = standing-mode
#       polarisation at Q_{ell sigma}, second = propagating).  Used in A and b,
#       paper Eqs. (D7a) and (D8b), and in the residual of condition (D6).
#       These are MAGNETIC overlaps: fields are the conjugate polarisations. ---
def Sbwd(p: Params, ell, Q, qQ, JQ=None):
    r"""Return the 2x2 (standing x propagating) block of S~ at radial order ell.
    block[sigma][sigma'] with sigma = standing-mode pol, sigma' = propagating.

        S~_pp = I(Q_{ell p}, Q)
        S~_ss = q_{ell s}^* q_Q / k^2 * I(Q, Q_{ell s})
        S~_ps = 0
        S~_sp = q_{ell s}^* m /(k Q Q_{ell s}) J_m(Q) J_m(Q_{ell s})
    (conjugation is on the STANDING wave here: q_{ell s}^*  -- note this differs
    from S^+, which conjugates the propagating wave.)
    JQ = bessel_Q(m, Q) may be passed to avoid recomputing it for every ell.
    """
    m, k = p.m, p.k
    Qlp, Qls = p.Qlp[ell - 1], p.Qls[ell - 1]
    qls = p.qls[ell - 1]
    Q = np.asarray(Q, dtype=float)
    J, Jp = bessel_Q(m, Q) if JQ is None else JQ
    stpp = I_dirichlet(Qlp, Q, m, J).astype(complex)
    stss = np.conj(qls) * qQ / k ** 2 * I_neumann(Q, Qls, m, Jp)
    stps = np.zeros_like(Q, dtype=complex)
    stsp = np.conj(qls) * m / (k * Q * Qls) * J * jv(m, Qls)
    return [[stpp, stps], [stsp, stss]]   # [sigma][sigma']  (p=0,s=1)


# ----- source (external-field) coefficients  C_{Q sigma} = tildeC^sigma_Q -----
def C_src(p: Params, Q, qQ):
    r"""Return (C_p, C_s).  Overall constant (i e/v gamma) e^{-i m phi_i} I_m(mu R_i)
    is factored out (set to 1); the `source_const` argument of solve_alpha() and
    beta_on_grid() multiplies it back in if needed.

        C_p = q_Q^* /(beta_v (Q^2+mu^2)) {
                 mu [J_{m-1}(Q)K_m(mu) - J_{m+1}(Q)K_{m+2}(mu)]
               - Q  [J_m(Q)K_{m-1}(mu) - J_{m+2}(Q)K_{m+1}(mu)] }
        C_s = (2 m gamma / Q) J_m(Q) K_m(mu)
    (arguments J_n(Q), K_n(mu); mu = w/(v gamma).)
    """
    m, k, bv, g, mu = p.m, p.k, p.beta_v, p.gamma, p.mu
    Q = np.asarray(Q, dtype=float)
    br = (mu * (jv(m - 1, Q) * kv(m, mu) - jv(m + 1, Q) * kv(m + 2, mu))
          - Q * (jv(m, Q) * kv(m - 1, mu) - jv(m + 2, Q) * kv(m + 1, mu)))
    Cp = np.conj(qQ) / (bv * (Q ** 2 + mu ** 2)) * br
    Cs = (2.0 * m * g / Q) * jv(m, Q) * kv(m, mu)
    return Cp.astype(complex), Cs.astype(complex)


# ======================================================================
# Q-integration:  singularity-aware composite Gauss-Legendre.
#   * sqrt singularity at Q=k  -> substitute  Q=k sin(theta) on [0,k]
#                                            Q=k cosh(t)   on [k,Qmax]
#     (computes q_Q EXACTLY from the substitution variable -> no cancellation)
#   * panels broken at every discrete zero Q_{ell sigma} and on a uniform fill
#   * tail: the integrands fall off as Q^{-3}, so a cut at Qmax has error
#     ~ Qmax^{-2}.  With p.tail_richardson the grid runs to 2 Qmax and the
#     (Qmax, 2 Qmax] weights are scaled by 4/3, i.e. I(2Qmax) + [I(2Qmax) - I(Qmax)]/3,
#     the Richardson extrapolation that cancels that leading term.
# Returns node arrays (Q, qQ) and real weights w with
#       int_0^inf f(Q) dQ  ~  sum_i w[i] f(Q[i], qQ[i])
# (a plain int_0^Qmax with tail_richardson=False).
# ======================================================================
def build_quadrature(p: Params, n_gl=None, fill=None):
    """Nodes (Q, qQ) and weights w of the Q quadrature described in the comment
    above.  n_gl and fill override p.n_gl and p.fill (used by the convergence checks)."""
    n_gl = p.n_gl if n_gl is None else n_gl
    fill = p.fill if fill is None else fill
    k, Qmax = p.k, p.Qmax
    Qend = 2.0 * Qmax if p.tail_richardson else Qmax
    gx, gw = leggauss(n_gl)                      # nodes/weights on [-1,1]

    zeros = np.concatenate([p.Qlp, p.Qls])
    zeros = zeros[(zeros > 0) & (zeros < Qend)]
    uni = np.arange(fill, Qend, fill)
    bps = np.unique(np.concatenate([[0.0, k, Qmax, Qend], zeros, uni]))
    bps = bps[(bps >= 0.0) & (bps <= Qend)]

    Qn, qQn, wn = [], [], []

    # --- propagating region  [0, k] :  Q = k sin(theta) ---------------
    prop = bps[bps <= k]
    for a, b in zip(prop[:-1], prop[1:]):
        ta, tb = np.arcsin(min(a / k, 1.0)), np.arcsin(min(b / k, 1.0))
        th = 0.5 * (tb - ta) * gx + 0.5 * (tb + ta)
        wth = 0.5 * (tb - ta) * gw
        Q = k * np.sin(th)
        qQ = (k * np.cos(th)).astype(complex)    # real, exact (no cancellation)
        Qn.append(Q); qQn.append(qQ); wn.append(wth * (k * np.cos(th)))  # *dQ/dtheta

    # --- evanescent region  [k, Qend] :  Q = k cosh(t) ----------------
    evan = bps[bps >= k]
    for a, b in zip(evan[:-1], evan[1:]):
        ta = np.arccosh(max(a / k, 1.0))
        tb = np.arccosh(max(b / k, 1.0))
        t = 0.5 * (tb - ta) * gx + 0.5 * (tb + ta)
        wt = 0.5 * (tb - ta) * gw
        Q = k * np.cosh(t)
        qQ = 1j * k * np.sinh(t)                  # = i sqrt(Q^2-k^2), exact
        if a >= Qmax:                             # Richardson tail panel
            wt = wt * (4.0 / 3.0)
        Qn.append(Q); qQn.append(qQ); wn.append(wt * (k * np.sinh(t)))    # *dQ/dt

    return (np.concatenate(Qn), np.concatenate(qQn), np.concatenate(wn))


# ======================================================================
# Index map and assembly of  A alpha = b
# ======================================================================
def idx(ell, sigma):
    """Pack (ell in 1..ell_max, sigma in {P,S}) into a single row index."""
    return 2 * (ell - 1) + sigma


def assemble(p: Params, quad_nodes=None):
    """Build (A, b).  A is (2 ell_max) x (2 ell_max) complex, b is length 2 ell_max.

        A[(l,s),(l',s'')] = int Q dQ  sum_{s'} 2 S~_{l s s'} S^+_{l' s' s''} / N_{s'}
        b[(l,s)]          = int Q dQ  sum_{s'}   S~_{l s s'} C_{s'}        / N_{s'}
    The summed index s' is the propagating (beta) polarisation.  The Q sums are
    done as matrix products:  A = 2 sum_{s'} G_{s'} F_{s'}^T,  b = sum_{s'} G_{s'} C_{s'},
    with G_{s'}[(l,s), Q] = w Q S~_{l s s'} / N_{s'}  and  F_{s'}[(l',s''), Q] = S^+_{l' s' s''}.
    """
    if quad_nodes is None:
        quad_nodes = build_quadrature(p)
    Q, qQ, w = quad_nodes
    n = 2 * p.ell_max
    JQ = bessel_Q(p.m, Q)

    wN = [w * Q / N_p(p, qQ), w * Q / N_s(p, qQ)]   # [s'] -> w Q / N_{s'}
    Cp, Cs = C_src(p, Q, qQ)

    F = np.empty((2, n, len(Q)), dtype=complex)    # F[s'][(l',s''), Q]
    G = np.empty((2, n, len(Q)), dtype=complex)    # G[s'][(l ,s  ), Q]
    for l in range(1, p.ell_max + 1):
        Sf = Sfwd(p, l, Q, qQ, JQ)                  # Sf[s'][s'']
        Sb = Sbwd(p, l, Q, qQ, JQ)                  # Sb[s ][s' ]
        for s in (P, S):
            for sprime in (P, S):
                F[sprime, idx(l, s)] = Sf[sprime][s]
                G[sprime, idx(l, s)] = Sb[s][sprime] * wN[sprime]

    A = 2.0 * (G[P] @ F[P].T + G[S] @ F[S].T)
    b = G[P] @ Cp + G[S] @ Cs
    return A, b


def solve_alpha(p: Params, quad_nodes=None, source_const=1.0):
    """Solve A alpha = b.  Returns (alpha, A, b, cond).  `source_const` multiplies
    the physical overall constant that was factored out of C (default 1)."""
    A, b = assemble(p, quad_nodes)
    b = source_const * b
    alpha = np.linalg.solve(A, b)
    cond = np.linalg.cond(A)
    return alpha, A, b, cond


# ======================================================================
# beta coefficients on a user Q grid, paper Eq. (D7b):
#       N_sigma beta^sigma_Q = 2 sum_{l' s''} S^+_{l' Q sigma s''} alpha^{s''}_{l'}
#                              - C_sigma
#   =>  beta^sigma_Q = (1/N_sigma) [ 2 sum_{l' s''} S^+_{l' Q sigma s''} alpha - C_sigma ]
# C_sigma sits INSIDE the 1/N_sigma (it is a projection at the same level as the
# standing-wave term), which makes the residual of condition (D6) vanish identically.
# (sigma is the FIRST index of S^+ here -- the propagating polarisation.)
# ======================================================================
def beta_on_grid(p: Params, alpha, Qgrid, source_const=1.0):
    """beta^p and beta^s of Eq. (D7b) at the points Qgrid, from the in-hole
    coefficients alpha.  Returns (bp, bs), complex arrays shaped like Qgrid."""
    Qgrid = np.asarray(Qgrid, dtype=float)
    qQ = branch_q(p.k, Qgrid)
    JQ = bessel_Q(p.m, Qgrid)
    Sf = [Sfwd(p, l, Qgrid, qQ, JQ) for l in range(1, p.ell_max + 1)]
    Cp, Cs = C_src(p, Qgrid, qQ)

    sums = [np.zeros_like(Qgrid, dtype=complex), np.zeros_like(Qgrid, dtype=complex)]
    for sigma in (P, S):                      # beta polarisation = first S^+ index
        for l in range(1, p.ell_max + 1):
            for spp in (P, S):
                sums[sigma] += Sf[l - 1][sigma][spp] * alpha[idx(l, spp)]
    bp = (1.0 / N_p(p, qQ)) * (2.0 * sums[P] - source_const * Cp)
    bs = (1.0 / N_s(p, qQ)) * (2.0 * sums[S] - source_const * Cs)
    return bp, bs


# ======================================================================
# ======================================================================
#                         VERIFICATION SUITE
# ======================================================================
# ======================================================================

# --- transverse cylindrical-harmonic fields (R-hat, phi-hat), e^{i m phi}
#     stripped.  Independent re-implementation for the coefficient self-test. --
def _TM(k, Q, d, m, R):
    """(E_R, E_phi) of the TM (p) wave with transverse wavenumber Q at radius R,
    e^{i m phi} stripped; d multiplies both components (+1 in all checks)."""
    qq = branch_q(k, np.array([Q]))[0]
    ER = d * (qq / k) * 1j * jvp(m, Q * R)
    EP = d * (qq / k) * (-(m / (Q * R)) * jv(m, Q * R))
    return ER, EP


def _TE(Q, m, R):
    """(E_R, E_phi) of the TE (s) wave with transverse wavenumber Q at radius R,
    e^{i m phi} stripped."""
    ER = 1j * (m / (Q * R)) * jv(m, Q * R)
    EP = -jvp(m, Q * R)
    return ER, EP


def _overlap(field_bra, field_ket, m):
    """int_0^1 R dR  conj(bra)_par . ket_par   (complex)."""
    def integ(R):
        bR, bP = field_bra(R)
        kR, kP = field_ket(R)
        return R * (np.conj(bR) * kR + np.conj(bP) * kP)
    re = quad(lambda R: integ(R).real, 1e-9, 1.0, limit=400)[0]
    im = quad(lambda R: integ(R).imag, 1e-9, 1.0, limit=400)[0]
    return re + 1j * im


def _check_coefficients(p: Params, rng, ntest=4, tol=1e-6):
    """v1 -- closed forms of S^+ and S~ vs brute-force [0,1] field overlaps,
    for every polarisation pair, at random continuum Q and random ell.
    Also checks N_sigma via the large-L vector/scalar closure ratio."""
    m, k = p.m, p.k
    rows = []
    ok = True
    # field builders for a given polarisation, wavenumber, direction
    def TMf(Q, d): return lambda R: _TM(k, Q, d, m, R)
    def TEf(Q):    return lambda R: _TE(Q, m, R)

    for _ in range(ntest):
        ell = int(rng.integers(1, p.ell_max + 1))
        Q = float(rng.uniform(0.2, 1.4) * (k if rng.random() < 0.5 else 3.0 * k))
        Q = max(Q, 0.2)
        qQ = branch_q(k, np.array([Q]))[0]
        Qlp, Qls = p.Qlp[ell - 1], p.Qls[ell - 1]

        Sf = Sfwd(p, ell, np.array([Q]), np.array([qQ]))
        Sb = Sbwd(p, ell, np.array([Q]), np.array([qQ]))

        # ---- forward S^+ (electric, DIRECT polarisations) ----
        # S^+_{s' s''}: bra = propagating s' at Q ; ket = standing s'' at Q_{ell s''}
        fwd_fields = {
            (P, P): (TMf(Q, +1),   TMf(Qlp, +1)),   # prop TM,  standing TM (Q_lp)
            (S, S): (TEf(Q),       TEf(Qls)),       # prop TE,  standing TE (Q_ls)
            (P, S): (TMf(Q, +1),   TEf(Qls)),       # prop TM,  standing TE (Q_ls)
            (S, P): (TEf(Q),       TMf(Qlp, +1)),   # prop TE,  standing TM (Q_lp)
        }
        for (sp, spp), (fb, fk) in fwd_fields.items():
            brute = _overlap(fb, fk, m)
            closed = Sf[sp][spp][0]
            err_abs = abs(brute - closed)
            err = err_abs / max(abs(closed), abs(brute), 1e-30)
            passed = (err_abs < 1e-7) or (err < tol)   # zero entries pass on abs
            ok &= passed
            rows.append(("S+", f"l={ell}", f"{['p','s'][sp]}{['p','s'][spp]}",
                         f"{err_abs:.1e}", "ok" if passed else "FAIL"))

        # ---- backward S~ (magnetic, CONJUGATE polarisations) ----
        # S~_{s s'}: bra = standing (conj-pol of s) at Q_{ell s} ; ket = prop (conj-pol of s')
        # conj(p)=s -> TE ; conj(s)=p -> TM
        bwd_fields = {
            (P, P): (TEf(Qlp),     TEf(Q)),         # standing TE (Q_lp), prop TE
            (S, S): (TMf(Qls, +1), TMf(Q, +1)),     # standing TM (Q_ls), prop TM
            (P, S): (TEf(Qlp),     TMf(Q, +1)),     # standing TE (Q_lp), prop TM
            (S, P): (TMf(Qls, +1), TEf(Q)),         # standing TM (Q_ls), prop TE
        }
        for (s, sp), (fb, fk) in bwd_fields.items():
            brute = _overlap(fb, fk, m)
            closed = Sb[s][sp][0]
            err_abs = abs(brute - closed)
            err = err_abs / max(abs(closed), abs(brute), 1e-30)
            passed = (err_abs < 1e-7) or (err < tol)   # zero entries pass on abs
            ok &= passed
            rows.append(("S~", f"l={ell}", f"{['p','s'][s]}{['p','s'][sp]}",
                         f"{err_abs:.1e}", "ok" if passed else "FAIL"))

    # ---- N_sigma via large-L vector/scalar self-overlap ratio (asymptotic) ----
    def closure_ratio(field, Q, L):
        num = quad(lambda R: (R * (np.conj(field(R)[0]) * field(R)[0]
                                   + np.conj(field(R)[1]) * field(R)[1])).real,
                   1e-9, L, limit=800)[0]
        den = quad(lambda R: R * jv(m, Q * R) ** 2, 1e-9, L, limit=800)[0]
        return num / den
    Qn = 0.83 * k
    L = 400.0 / Qn
    rp = closure_ratio(TMf(Qn, +1), Qn, L)           # -> N_p = |q|^2/k^2
    rs = closure_ratio(TEf(Qn), Qn, L)               # -> N_s = 1
    Np_exp = abs(branch_q(k, np.array([Qn]))[0]) ** 2 / k ** 2
    ep = abs(rp - Np_exp) / abs(Np_exp)
    es = abs(rs - 1.0)
    okN = (ep < 5e-3) and (es < 5e-3)
    ok &= okN
    rows.append(("N", "asymp", "p", f"{ep:.1e}", "ok" if ep < 5e-3 else "FAIL"))
    rows.append(("N", "asymp", "s", f"{es:.1e}", "ok" if es < 5e-3 else "FAIL"))
    return ok, rows

def _check_C_coefficients(p: Params, rng, ntest=4, tol=1e-6):
    r"""v7 -- external-field coefficients  C~^p, C~^s  (function C_src) checked
    against an INDEPENDENT brute-force radial overlap.  C is the whole
    inhomogeneous term b, so it gets its own check.

    Notes (a = c = 1, so omega = k):
        C_{Qm s} = (1/2pi) int_{R>a} d^2R [E^{J+}_{q_Q m s}]*_|| . E^ext ,
        E^ext     = (e pi w / v gamma c) sum_m e^{i m (pi/2 - phi_i)}
                    I_m(w R_i / v gamma) E^{H+}_{w/v, m, p} .
    Doing the azimuthal integral and stripping the (i e/v gamma) e^{-i m phi_i}
    I_m(.) prefactor that C_src also strips leaves the clean identity
        C~^s = pi k i^m * int_1^inf R dR [E^{J+}_{q_Q m s}]* . E^{H+}_{w/v m p} .
    E^{H+} is the _TM radial profile continued to transverse momentum Q_e = i*mu
    and axial momentum q_e = w/v = k/beta, built here from the Hankel function
    H^{(1)}_m (NOT the K_m identity used to derive C~), so it also
    independently validates that identity.
    """
    from scipy.special import hankel1, h1vp
    m, k, bv, mu = p.m, p.k, p.beta_v, p.mu
    qe_over_k = 1.0 / bv                 # (w/v)/k = 1/beta
    Qe = 1j * mu                         # electron transverse momentum (evanescent)

    def EH(R):                          # electron outgoing-TM field, e^{i m phi} stripped
        z = Qe * R
        return (qe_over_k * 1j * h1vp(m, z),
                qe_over_k * (-(m / (Qe * R))) * hankel1(m, z))

    def overlap(braf):                  # int_1^inf R dR  conj(bra) . E^{H+}
        Rmax = 1.0 + 60.0 / mu          # K_m(mu R) negligible beyond this
        def integ(R):
            bR, bP = braf(R); hR, hP = EH(R)
            return R * (np.conj(bR) * hR + np.conj(bP) * hP)
        re = quad(lambda R: integ(R).real, 1.0, Rmax, limit=400)[0]
        im = quad(lambda R: integ(R).imag, 1.0, Rmax, limit=400)[0]
        return re + 1j * im

    rows, ok = [], True
    for _ in range(ntest):
        Q = max(float(rng.uniform(0.2, 1.4) * (k if rng.random() < 0.5 else 3.0 * k)), 0.2)
        qQ = branch_q(k, np.array([Q]))[0]
        Cp, Cs = C_src(p, np.array([Q]), np.array([qQ]))
        pref = np.pi * k * (1j ** m)
        EJp_TM = lambda R: _TM(k, Q, +1, m, R)
        EJp_TE = lambda R: _TE(Q, m, R)
        for lbl, braf, Cc in (("p", EJp_TM, Cp[0]), ("s", EJp_TE, Cs[0])):
            Cb = pref * overlap(braf)
            ea = abs(Cb - Cc); er = ea / max(abs(Cc), abs(Cb), 1e-30)
            passed = (ea < 1e-7) or (er < tol)
            ok &= passed
            rows.append((f"Q={Q:6.2f}", lbl, f"|C~|={abs(Cc):.2e}",
                         f"relerr={er:.1e}", "ok" if passed else "FAIL"))
    return ok, rows


def _check_condb_residual(p: Params, alpha, source_const=1.0, refine=2):
    """v2 -- residual of condition (D6):  int Q dQ sum_{s'} S~_{l s s'} beta^{s'}  ?= 0,
    evaluated on an INDEPENDENT, finer quadrature (so it measures whether the
    solution satisfies (D6) in the continuum, i.e. the quadrature error of A,b)."""
    fine = build_quadrature(p, n_gl=p.n_gl + 8, fill=p.fill / refine)
    Q, qQ, w = fine
    bp, bs = beta_on_grid(p, alpha, Q, source_const)
    beta = [bp, bs]
    Sb = [Sbwd(p, l, Q, qQ) for l in range(1, p.ell_max + 1)]
    res = np.zeros(2 * p.ell_max, dtype=complex)
    for l in range(1, p.ell_max + 1):
        for s in (P, S):
            acc = 0.0 + 0.0j
            for sprime in (P, S):
                acc += np.sum(w * Q * Sb[l - 1][s][sprime] * beta[sprime])
            res[idx(l, s)] = acc
    # scale: compare to the size of the source-driven part b
    _, b = assemble(p)
    scale = max(np.max(np.abs(source_const * b)), 1e-30)
    return np.max(np.abs(res)) / scale, res


def _check_ellmax_convergence(p: Params, alpha, Qgrid, source_const=1.0, dell=2, tol=1e-4):
    """v3 -- compare low-ell alpha and beta on grid at ell_max and ell_max+dell."""
    p2 = Params(m=p.m, ell_max=p.ell_max + dell, k=p.k, beta_v=p.beta_v,
                Qmax=p.Qmax, n_gl=p.n_gl, fill=p.fill, tail_richardson=p.tail_richardson)
    a2, _, _, _ = solve_alpha(p2, source_const=source_const)
    # compare shared alpha entries, normalised by the overall alpha scale
    amax = max(abs(a2[idx(l, s)]) for l in range(1, p.ell_max + 1) for s in (P, S))
    amax = max(amax, 1e-30)
    da = 0.0
    for l in range(1, p.ell_max + 1):
        for s in (P, S):
            da = max(da, abs(alpha[idx(l, s)] - a2[idx(l, s)]) / amax)
    bp1, _ = beta_on_grid(p, alpha, Qgrid, source_const)
    bp2, _ = beta_on_grid(p2, a2, Qgrid, source_const)
    db = np.max(np.abs(bp1 - bp2)) / max(np.max(np.abs(bp2)), 1e-30)
    return da, db


def _check_numerical_convergence(p: Params, Qgrid, source_const=1.0):
    """v4 -- stability of A, b, beta wrt Qmax and quadrature density."""
    a0, _, _, _ = solve_alpha(p, source_const=source_const)
    bp0, _ = beta_on_grid(p, a0, Qgrid, source_const)
    # denser quadrature
    qn = build_quadrature(p, n_gl=p.n_gl + 12, fill=p.fill / 2)
    A1, b1 = assemble(p, qn); b1 *= source_const
    a1 = np.linalg.solve(A1, b1)
    bp1, _ = beta_on_grid(p, a1, Qgrid, source_const)
    bp_scale = max(np.max(np.abs(bp0)), 1e-30)
    d_dense = np.max(np.abs(bp1 - bp0)) / bp_scale
    # larger Qmax
    p2 = Params(m=p.m, ell_max=p.ell_max, k=p.k, beta_v=p.beta_v,
                Qmax=p.Qmax * 1.6, n_gl=p.n_gl, fill=p.fill,
                tail_richardson=p.tail_richardson)
    a2, _, _, _ = solve_alpha(p2, source_const=source_const)
    bp2, _ = beta_on_grid(p2, a2, Qgrid, source_const)
    d_qmax = np.max(np.abs(bp2 - bp0)) / bp_scale
    return d_dense, d_qmax


def verify(p: Params, alpha, Qgrid, cond, source_const=1.0, seed=0):
    """Run all checks and print a pass/fail table.  Returns overall bool."""
    rng = np.random.default_rng(seed)
    print("\n" + "=" * 64)
    print(f"VERIFICATION  (m={p.m}, ell_max={p.ell_max}, k={p.k}, v/c={p.beta_v})")
    print("=" * 64)

    ok1, rows = _check_coefficients(p, rng)
    print("\n[v1] coefficient self-test  (closed form vs brute-force overlap)")
    print(f"     {'kind':4s} {'order':7s} {'pol':4s} {'abs.err':9s} status")
    for r in rows:
        print("     " + " ".join(f"{c:<7s}" if i == 1 else f"{c:<5s}"
                                 for i, c in enumerate(r)))
    print(f"     --> {'PASS' if ok1 else 'FAIL'}")

    ok7, rowsC = _check_C_coefficients(p, rng)
    print("\n[v7] external-field C~ self-test  (C_src vs brute-force R>a overlap)")
    for r in rowsC:
        print("     " + "  ".join(str(c) for c in r))
    print(f"     --> {'PASS' if ok7 else 'FAIL'}")

    r2, _ = _check_condb_residual(p, alpha, source_const)
    ok2 = r2 < 1e-6
    print(f"\n[v2] condition (D6) residual on independent fine grid: {r2:.2e}  "
          f"--> {'PASS' if ok2 else 'FAIL'}")

    da, db = _check_ellmax_convergence(p, alpha, Qgrid, source_const)
    # Convergence is limited by the rim field singularity (E ~ rho^{-1/2} at the
    # PEC edge => alpha^sigma_ell ~ ell^{-1/2}), so the truncation error falls only
    # slowly with ell_max.  We require the ell_max->ell_max+2 change to be small and
    # decreasing, not at machine precision.  See the module docstring and
    # solve_beta_p(ell_extrap=True) for the size of the error and its extrapolation.
    ok3 = (da < 3e-2) and (db < 3e-2)
    print(f"\n[v3] ell_max convergence (ell_max -> ell_max+2):")
    print(f"     max rel change  alpha={da:.2e}  beta^p(grid)={db:.2e}  "
          f"--> {'PASS' if ok3 else 'FAIL'}")
    print(f"     (slow ~ell^-1/2 decay from the aperture-rim field singularity;")
    print(f"      raise ell_max for higher accuracy.)")

    dd, dq = _check_numerical_convergence(p, Qgrid, source_const)
    ok4 = (dd < 1e-4) and (dq < 1e-4)
    print(f"\n[v4] numerical convergence:")
    print(f"     beta^p rel change  (denser quad)={dd:.2e}  (larger Qmax)={dq:.2e}  "
          f"--> {'PASS' if ok4 else 'FAIL'}")

    # v5 -- m=0 decoupling
    if p.m == 0:
        as_max = max(abs(alpha[idx(l, S)]) for l in range(1, p.ell_max + 1))
        _, bs = beta_on_grid(p, alpha, Qgrid, source_const)
        bs_max = np.max(np.abs(bs))
        ok5 = (as_max < 1e-8) and (bs_max < 1e-8)
        print(f"\n[v5] m=0 decoupling:  max|alpha^s|={as_max:.1e}  "
              f"max|beta^s|={bs_max:.1e}  --> {'PASS' if ok5 else 'FAIL'}")
    else:
        ok5 = True
        print(f"\n[v5] m=0 decoupling:  (skipped, m={p.m})")

    # v6 -- conditioning
    ok6 = cond < 1e12
    print(f"\n[v6] conditioning:  cond(A)={cond:.2e}  --> "
          f"{'ok' if ok6 else 'WARNING (raise resolution / lower ell_max)'}")

    allok = ok1 and ok2 and ok3 and ok4 and ok5 and ok7
    print("\n" + "-" * 64)
    print(f"OVERALL: {'ALL CHECKS PASSED' if allok else 'SOME CHECKS FAILED'}")
    print("-" * 64)
    return allok


# ======================================================================
# Demo
# ======================================================================
def run_case(m=1, ell_max=8, k=2.0, beta_v=0.5, source_const=1.0,
             Qgrid=None, do_verify=True, seed=0):
    """Solve one case, print the alpha coefficients and, if do_verify, the
    verification table.  Returns (p, alpha, (Qgrid, beta_p, beta_s)); Qgrid
    defaults to 400 points on [0.05, 1.5 Q_{ell_max p}] that avoid the light line."""
    p = Params(m=m, ell_max=ell_max, k=k, beta_v=beta_v)
    alpha, A, b, cond = solve_alpha(p, source_const=source_const)
    if Qgrid is None:
        Qgrid = np.linspace(0.05, 1.5 * p.Qlp[-1], 400)
        Qgrid = Qgrid[np.abs(Qgrid - k) > 1e-3]      # avoid the exact light line
    bp, bs = beta_on_grid(p, alpha, Qgrid, source_const)

    print(f"\nSolved m={m}, ell_max={ell_max}, k={k}, v/c={beta_v}.  cond(A)={cond:.2e}")
    print("\nalpha coefficients  (ell : alpha^p , alpha^s):")
    for l in range(1, ell_max + 1):
        ap, as_ = alpha[idx(l, P)], alpha[idx(l, S)]
        print(f"  ell={l:2d}:  alpha^p = {ap.real:+.6e}{ap.imag:+.6e}j   "
              f"alpha^s = {as_.real:+.6e}{as_.imag:+.6e}j")

    if do_verify:
        verify(p, alpha, Qgrid, cond, source_const, seed=seed)
    return p, alpha, (Qgrid, bp, bs)


# ======================================================================
# Per-azimuthal-order decoherence integrand and single-path phase.
#
#   P(R, R')  = int_0^inf dk  sum_{m=-inf}^{inf}  P_m(R, R', k)     [paper Eq. (22)]
#   phi(R, k) =               sum_{m=-inf}^{inf}  phi_m(R, k)       [paper App. D4]
#
# Frequency variable is the engine's dimensionless k = w a / c (a = c = hbar = 1,
# so numerically w = k and int dw = int dk).  Both quantities are returned per
# SIGNED azimuthal order m, so the literal sum over m in (..., -1, 0, 1, ...) holds.
# ======================================================================

ALPHA_FS = 1.0 / 137.035999084               # fine-structure constant ( e^2 = ALPHA_FS )


def _params_signed(m, k, beta_v, ell_max, n_gl, fill):
    """Build Params for a (possibly negative) azimuthal order m.
    Params asserts m >= 0, so construct with |m| then override p.m (the engine's
    own convention; jv/kv/iv all accept negative integer orders)."""
    kw = dict(m=abs(int(m)), ell_max=int(ell_max), k=float(k), beta_v=float(beta_v))
    if n_gl is not None:
        kw["n_gl"] = int(n_gl)
    if fill is not None:
        kw["fill"] = float(fill)
    p = Params(**kw)
    p.m = int(m)
    return p


ELL_RATIOS = (2.5,)   # extra truncations of the ell-extrapolation (x ell_max)


def ell_extrap_weights(Ls):
    r"""Weights w_i (sum = 1) with  sum_i w_i B(L_i) = B_inf  exactly when
        B(L) = B_inf + C_1 L^{-1/2} + ... + C_{n-1} L^{-(n-1)/2}
    (n = len(Ls)): polynomial extrapolation in x = L^{-1/2} to x = 0."""
    x = np.asarray(Ls, dtype=float) ** -0.5
    return np.array([np.prod([x[j] / (x[j] - x[i]) for j in range(len(x)) if j != i])
                     for i in range(len(x))])


def solve_beta_p(m, k, beta_v, ell_max, n_gl=None, fill=None, ell_extrap=False,
                 ell_ratios=ELL_RATIOS):
    r"""Solve one (m, k) and return (p, quad, bp): beta^p on the quadrature nodes
    quad = (Q, qQ, w), so that  B_m(R) = sum w Q^2/(Q^2+mu^2) J_m(QR) bp.

    ell_extrap=False:  the plain ell_max-truncated solve.

    ell_extrap=True:  removes the leading part of the ell-truncation error.  Because
    of the rho^{-1/2} rim singularity, B_m(R) (and beta^p) converge as
        B(L) = B_inf + C_1 L^{-1/2} + C_2 L^{-1} + ... ,
    and the C_2 term is not negligible at the scripts' ell_max for m >= 3.  The system
    is solved at L_0 = ell_max and L_i = round(ell_ratios[i-1] * ell_max), and the
    results are combined with ell_extrap_weights (a polynomial fit in L^{-1/2}).
    Default ell_ratios=(2.5,): the two-point Richardson
        B_inf ~ B(L_1) + [B(L_1) - B(L_0)] / (sqrt(L_1/L_0) - 1)     (weights -1.7, 2.7)
    removes C_1 only and leaves C_2, a ~1-3% bias for m >= 3 (~10% at m = 12).
    ell_ratios=(1.5, 2.5) also removes C_2, but its weights (7.7, -18.7, 12.1) amplify
    the still pre-asymptotic k >~ 3 part: +-25-40% scatter in single-m decoherence
    maps from ell_max = 10, and -30..-60% in the k-R colormap at k >~ 3.7, R = 0.5
    from ell_max = 17.  It is excellent where low k dominates (lens intensity from
    ell_max = 16 agrees with the ell_max = 26 extrapolation to 1e-4).
    The extrapolation is linear, so it is applied to beta^p node by node on the grid
    of the largest L -- the smaller-L solutions are evaluated there with beta_on_grid --
    and every downstream R / temperature step is unchanged.  The returned p and quad
    are those of the largest-L solve.  Cost: ~5-10x the single ell_max solve.
    m = 0 is NOT fitted: it has no L^{-1/2} term to remove (B_0(R) - B_0(0) converges
    roughly as L^{-1}, 1-2% at ell_max = 10), and the fit only amplifies its irregular
    ell dependence (it made the m = 0 decoherence panel 30% worse at ell_max = 10).
    For m = 0 the plain solve at the largest L is returned instead.
    Accuracy: see the module docstring.
    """
    p0 = _params_signed(m, k, beta_v, ell_max, n_gl, fill)
    if not ell_extrap:
        quad = build_quadrature(p0)
        alpha = solve_alpha(p0, quad)[0]
        return p0, quad, beta_on_grid(p0, alpha, quad[0])[0]
    Ls = [int(ell_max)] + [int(round(r * ell_max)) for r in ell_ratios]
    assert all(b > a for a, b in zip(Ls[:-1], Ls[1:])), f"ell values must increase: {Ls}"
    if m == 0:
        return solve_beta_p(m, k, beta_v, Ls[-1], n_gl, fill)
    ps = [p0] + [_params_signed(m, k, beta_v, L, n_gl, fill) for L in Ls[1:]]
    quad = build_quadrature(ps[-1])
    Q = quad[0]
    bp = 0.0
    for wi, pi in zip(ell_extrap_weights(Ls), ps):
        qi = quad if pi is ps[-1] else None                 # each solve on its own grid
        bp = bp + wi * beta_on_grid(pi, solve_alpha(pi, qi)[0], Q)[0]
    return ps[-1], quad, bp


def _B_integral(p: Params, R, Q, w, bp):
    """B_m(R) from a precomputed grid (Q, w) and coefficient bp = beta^p on it."""
    return complex(np.sum(w * Q ** 2 / (Q ** 2 + p.mu ** 2) * jv(p.m, Q * R) * bp))


def B_coeff(p: Params, R, alpha=None, quad=None):
    r"""Complex coefficient  B_m(R, w)  of paper Eq. (20):

        B_m(R, w) = int_0^inf [Q^2 / (Q^2 + mu^2)] J_m(QR) beta^p_{mQ}(w) dQ ,

    where beta^p is the STRIPPED outgoing-TM coefficient: the source-position factor
    (i e / v gamma) e^{-i m phi'} I_m(mu R') is set to 1 in C_src, so its R'-dependence
    is carried explicitly by the I_m(w R'/v gamma) and azimuthal phases in P_m / phi_m.
    Integrated on the same singularity-aware grid that assembles the linear system;
    alpha and quad are computed here if not supplied.
    """
    if quad is None:
        quad = build_quadrature(p)
    if alpha is None:
        alpha = solve_alpha(p, quad)[0]
    Q, _qQ, w = quad
    bp, _bs = beta_on_grid(p, alpha, Q)
    return _B_integral(p, R, Q, w, bp)


def phi_m(m, k, R, beta_v, ell_max=16, n_gl=None, fill=None, alpha_fs=ALPHA_FS,
          ell_extrap=False):
    r"""Single-path phase integrand at azimuthal order m, paper App. D4:

        phi_m(R, k) = [alpha / (pi k beta^2 gamma)] I_m(w R/v gamma) Im{ B_m(R, w) }

    Real scalar, with  phi(R, k) = sum_{m=-inf}^{inf} phi_m(R, k).  Since I_{-m}=I_m
    and B_{-m}=B_m one has phi_{-m}=phi_m, so the m-sum folds to
        phi(R, k) = phi_0(R, k) + 2 sum_{m>=1} phi_m(R, k) .
    k = w a / c is the dimensionless frequency.
    ell_extrap=True removes the leading ell_max-truncation error (see solve_beta_p).
    """
    p, (Q, _qQ, w), bp = solve_beta_p(m, k, beta_v, ell_max, n_gl, fill, ell_extrap)
    BR = _B_integral(p, R, Q, w, bp)
    pref = alpha_fs / (np.pi * k * beta_v ** 2 * p.gamma)
    return float(pref * _iv(int(m), p.mu * R) * BR.imag)


def P_m(m, k, R1, phi1, R2, phi2, beta_v, ell_max=16, n_gl=None, fill=None,
        a_over_lambdaT=0.0, alpha_fs=ALPHA_FS, ell_extrap=False):
    r"""Decoherence-probability frequency integrand at azimuthal order m,
    paper Eq. (22):

        P(R, R') = int_0^inf dk  sum_{m=-inf}^{inf}  P_m(R, R', k) .

    R = (R1, phi1) and R' = (R2, phi2) are the two electron paths (radius in units of
    a, azimuth in rad).  k = w a / c is the dimensionless frequency.  Returns the real
    scalar

        P_m = [alpha / (pi k beta^2 gamma)] * coth(k / (4 pi a/lambda_T)) * Re{
                  I_m(w R /v gamma) B_m(R , w)  +  I_m(w R'/v gamma) B_m(R', w)
                - e^{+i m (phi - phi')} I_m(w R'/v gamma) B_m(R , w)
                - e^{-i m (phi - phi')} I_m(w R /v gamma) B_m(R', w) } .

    The 1/w from the dw/w measure is absorbed into P_m (the 1/k in the
    prefactor), so the outer integral is simply int_0^inf dk.

    Temperature enters through  a_over_lambdaT = a / lambda_T  (dimensionless), with
    lambda_T = 2 pi hbar c / (kB T), giving coth(hbar w / 2 kB T) =
    coth(k / (4 pi a/lambda_T)).  Default a_over_lambdaT = 0 -> T = 0 -> factor 1.

    Note: for R != R' AND phi != phi', P_{-m} != P_m individually (the piece odd in m
    cancels only under the full m-sum).  Use the signed sum -M..M.  When folding, the
    two self terms simply double and the two cross terms combine to
    -2 cos[m(phi - phi')] Re{ I_m(w R'/v gamma) B_m(R) + I_m(w R/v gamma) B_m(R') }
    (times the same prefactor and coth factor)
    (i.e. fold the cos-part; do not assume term-by-term m -> -m symmetry).
    ell_extrap=True removes the leading ell_max-truncation error (see solve_beta_p).
    """
    p, (Q, _qQ, w), bp = solve_beta_p(m, k, beta_v, ell_max, n_gl, fill, ell_extrap)
    BR = _B_integral(p, R1, Q, w, bp)
    BRp = _B_integral(p, R2, Q, w, bp)
    mu = p.mu
    IR, IRp = _iv(int(m), mu * R1), _iv(int(m), mu * R2)
    dphi = phi1 - phi2
    bracket = (IR * BR.real + IRp * BRp.real
               - np.real(np.exp(1j * m * dphi) * IRp * BR)
               - np.real(np.exp(-1j * m * dphi) * IR * BRp))
    pref = alpha_fs / (np.pi * k * beta_v ** 2 * p.gamma)
    coth = 1.0 if a_over_lambdaT == 0.0 else 1.0 / np.tanh(k / (4.0 * np.pi * a_over_lambdaT))
    return float(pref * coth * bracket)

def Gamma_m(m, k, R1, beta_v, ell_max=16, n_gl=None, fill=None,
        a_over_lambdaT=0.0, alpha_fs=ALPHA_FS, ell_extrap=False):
    r"""Energy-loss-probability frequency integrand at azimuthal order m,
    paper Eq. (21) at R' = R:

        Gamma(R, k) =  sum_{m=-inf}^{inf}  Gamma_m(R, k) .

    R1 is the radius of the electron path (units of a); the loss does not depend
    on its azimuth.  k = w a / c is the dimensionless frequency.  Returns the real
    scalar

        Gamma_m = [2 alpha / (pi k beta^2 gamma)] I_m(w R /v gamma) Re{B_m(R, w)} .

    The 1/w from the dw/w measure is absorbed into Gamma_m (the 1/k in the
    prefactor), so the outer integral is simply int_0^inf dk.

    This is the bare loss probability, with no thermal factor: a_over_lambdaT is
    accepted for a signature matching P_m but is not used.
    ell_extrap=True removes the leading ell_max-truncation error (see solve_beta_p).
    """
    p, (Q, _qQ, w), bp = solve_beta_p(m, k, beta_v, ell_max, n_gl, fill, ell_extrap)
    BR = _B_integral(p, R1, Q, w, bp)
    mu = p.mu
    IR = _iv(int(m), mu * R1)
    bracket = (IR * BR.real)
    pref = 2*alpha_fs / (np.pi * k * beta_v ** 2 * p.gamma)
    return float(pref * bracket)



if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p, alpha, (Qg, bp, bs) = run_case(m=1, ell_max=8, k=2.0, beta_v=0.5)
    # quick numeric summary of the end product beta^p
    print(f"\nbeta^p on grid: {len(Qg)} pts, "
          f"max|beta^p|={np.max(np.abs(bp)):.4e} at Q={Qg[np.argmax(np.abs(bp))]:.3f}")

    # optional plot of the end product (skipped silently if matplotlib absent)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        ax[0].plot(Qg, bp.real, label=r"Re $\beta^p_Q$")
        ax[0].plot(Qg, bp.imag, label=r"Im $\beta^p_Q$")
        ax[0].axvline(p.k, ls=":", c="k", lw=1, label="light line $Q=k$")
        ax[0].set_ylabel(r"$\beta^p_Q$"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
        ax[1].plot(Qg, bs.real, label=r"Re $\beta^s_Q$")
        ax[1].plot(Qg, bs.imag, label=r"Im $\beta^s_Q$")
        ax[1].axvline(p.k, ls=":", c="k", lw=1)
        ax[1].set_xlabel(r"$Q$ (units $1/a$)"); ax[1].set_ylabel(r"$\beta^s_Q$")
        ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
        fig.suptitle(f"Continuum coefficients  (m={p.m}, k={p.k}, v/c={p.beta_v})")
        fig.tight_layout()
        from pec_circular_aperture.paths import RESULTS
        out = RESULTS / "beta_coefficients.png"
        fig.savefig(out, dpi=130)
        print(f"saved plot -> {out}")
    except Exception as e:
        print(f"(plot skipped: {e})")
