# %% ========================================================================
#  Electron-lens focal-plane intensity  --  circular hole in a PEC film
#  (paper Eq. (24)): the aperture result of Fig. S3 in the Supplemental Material
#  of Velasco & Garcia de Abajo, PRB 114, 225402 (2026).
#  ---------------------------------------------------------------------------
#  An electron beam passes through a circular aperture of radius a in a
#  perfectly conducting film; a lens of radius b = a and focal length f
#  (NA = b/f) images the exit wave onto an analyzer plane.  The recorded intensity is
#
#    I(x) = 2 pi f^2 \int_0^{2pi} dphi \int_0^{NA} th dth \int_0^{NA} th' dth'
#             exp[ -P(th f, th' f, phi) + i chi(th f, th' f) ]
#             J_0( 2 pi (x/lambda_e) sqrt(th^2 + th'^2 - 2 th th' cos phi) ),
#
#  with th = eta*NA, eta = R/a in [0,1] (so th f = eta a).  The J_0 argument uses
#  the path SEPARATION |r'-r''|/a = sqrt(eta^2 + eta'^2 - 2 eta eta' cos phi)
#
#  P   = decoherence probability  (paper Eq. (22));  symmetric, phi-dependent.
#  chi = single-path phase difference  Phi(eta') - Phi(eta)  (paper App. D4);
#        antisymmetric in eta<->eta', phi-independent, and -- having no thermal
#        coth factor -- INDEPENDENT of the hole radius a.  Because chi is odd
#        under eta<->eta', exp(i chi) -> cos(chi) over the symmetric domain.
#
#  The hole radius a enters P ONLY through coth(hbar omega / 2 k_B T) =
#  coth(k / (4 pi a/lambda_T)); the mode-matching coefficients B_m(eta, k) are
#  a-independent.  We therefore solve for B_m ONCE and reuse it for every a.
#  No L/a interaction-length factor exists for a thin aperture (unlike the
#  cylindrical hole of the paper), so the decoherence here is intrinsically of
#  order alpha.
#
#  Convention of pec_circular_aperture.aperture_coeffs:
#  decoherence -> Re{B_m},  phase -> Im{B_m}
#  (P_m uses BR.real, phi_m uses BR.imag).  The precompute is validated against
#  ac.P_m / ac.phi_m to machine precision.
#
#  Decoherence CONVERGES over frequency: its k-integrand tends to a constant as
#  omega -> 0, unlike the loss probability, which grows as 1/omega.  No
#  regularization is needed.
# ===========================================================================
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from scipy.special import j0, iv, jv
from pec_circular_aperture import aperture_coeffs as ac
from pec_circular_aperture.paths import RESULTS

pi = np.pi

# ----------------------------- fixed physics ------------------------------
BETA  = 0.5                                  # electron velocity  v / c
GAMMA = 1.0/np.sqrt(1.0-BETA**2)
NA    = 0.02                                 # numerical aperture  b/f  (b = a)
HBARC_EVUM = 0.1973269804                    # hbar c   [eV um]
KT_300     = 8.617333262e-5*300.0            # k_B T at 300 K  [eV]
LAMBDA_T_UM = 2.0*pi*HBARC_EVUM/KT_300       # thermal wavelength  ~ 47.96 um

# a enters only through a/lambda_T, which is linear in T, so a temperature
# sweep at fixed a is the same as a radius sweep at fixed T.
A_FIX = 500                        # hole radius a [um]
TEMPS = [300,500,700,900,1200]     # temperatures [K]


# equivalent hole radii at TEMPS[0], one per temperature [um]
A_VALUES_UM = {f"{t} K": A_FIX*(t/TEMPS[0]) for t in TEMPS}
A_DECOMP    = "1200 K" # temperature used in the decomposition panel
# --------------------------- numerics (edit freely) -----------------------
MMAX  = 50                 # azimuthal orders m = 0..MMAX  (each +-m folded)
N_ETA = 32                 # radial grid  eta = R/a in [0,1]
N_PHI = 48                 # azimuth nodes for the lens integral
N_K   = 44                 # frequency nodes  k = omega a / c   (log-spaced)
ELL   = 16                 # multipole truncation in the mode-matching solve
ELL_EXTRAP = True          # also solve at 2.5*ELL and extrapolate in ELL^(-1/2) to remove the
                           # ell-truncation bias (docs/convergence.md); False = plain solve at
                           # ELL
NGL   = 16                 # Gauss-Legendre nodes per quadrature panel
K_MIN, K_MAX = 1.0e-3, 40.0

eta = np.linspace(1.0e-3, 1.0, N_ETA)
t_k = np.linspace(np.log(K_MIN), np.log(K_MAX), N_K); kgrid = np.exp(t_k)
phi = np.linspace(0.0, pi, N_PHI)            # integrand even in phi -> [0, pi]

X_NORM = 400.0             # integrate to here for the area normalization
X_PLOT = 150.0             # plot range +- X_PLOT  (x in units of lambda_e)
N_X    = 500
x_pos  = np.linspace(0.0, X_NORM, N_X)       # x/lambda_e >= 0 (intensity is even)


# --------- precompute B_m(eta, k) ONCE  (a-independent mode matching) ------
def precompute_Bm():
    mu  = kgrid/(BETA*GAMMA)
    Bre = np.zeros((MMAX+1, N_ETA, N_K))     # Re{B_m} -> decoherence
    Bim = np.zeros_like(Bre)                 # Im{B_m} -> phase
    Iv  = np.zeros_like(Bre)                 # I_m(mu eta)
    for m in range(MMAX+1):
        for jk, k in enumerate(kgrid):
            p, (Q, _qv, w), bp = ac.solve_beta_p(m, k, BETA, ELL, NGL, ell_extrap=ELL_EXTRAP)
            B = (w*Q**2/(Q**2+p.mu**2)*bp) @ jv(m, np.outer(Q, eta))   # B_m(eta), all eta
            Bre[m, :, jk] = B.real
            Bim[m, :, jk] = B.imag
            Iv [m, :, jk] = iv(m, mu[jk]*eta)
    return Bre, Bim, Iv


# trapezoid rule on the uniform ln-k grid:  int dk f = int d(ln k) k f ~ sum_k _wtrap k f.
# MSRP and MSRX below also include the prefactor _pref (and MSRP the coth factor).
_dt    = t_k[1]-t_k[0]
_wtrap = np.full(N_K, _dt); _wtrap[0] *= 0.5; _wtrap[-1] *= 0.5
_pref  = ac.ALPHA_FS/(pi*kgrid*BETA**2*GAMMA)   # alpha/(pi k beta^2 gamma); 1/omega absorbed
_wt    = np.ones(MMAX+1); _wt[1:] = 2.0         # fold +-m  (m>=1 counted twice)


def assemble_P(Bre, Iv, aoT):
    """Decoherence P(eta,eta',phi) = C0(eta,eta') - sum_m cross[m](eta,eta') cos(m phi)
       at a/lambda_T = aoT, with each +-m pair folded into m >= 0 (weights _wt).
       Returns (C0, cross):
         C0[i,j]      = S(eta_i) + S(eta_j),
                        S(eta) = sum_m _wt[m] int dk pref coth I_m(mu eta) Re{B_m(eta)};
         cross[m,i,j] = _wt[m] int dk pref coth [Re{B_m(eta_i)} I_m(mu eta_j)
                                                 + I_m(mu eta_i) Re{B_m(eta_j)}]."""
    coth = np.ones_like(kgrid) if aoT <= 0 else 1.0/np.tanh(kgrid/(4.0*pi*aoT))
    MSRP = _wtrap*kgrid*_pref*coth
    D  = np.zeros(N_ETA)
    cross = np.zeros((MMAX+1, N_ETA, N_ETA))
    for m in range(MMAX+1):
        D  += _wt[m]*np.einsum('ik,k->i', Iv[m]*Bre[m], MSRP)         # self  -> C0
        T1  = np.einsum('ik,k,jk->ij', Bre[m], MSRP, Iv[m])           # cross
        cross[m] = _wt[m]*(T1 + T1.T)
    return D[:, None] + D[None, :], cross


def assemble_chi(Bim, Iv):
    """Phase difference  chi(eta,eta') = Phi(eta') - Phi(eta)  (docs/theory.md; NO coth
       -> a-independent).  Only cos(chi) enters the intensity, so the sign does not matter."""
    MSRX = _wtrap*kgrid*_pref
    Phi  = np.zeros(N_ETA)
    for m in range(MMAX+1):
        Phi += _wt[m]*np.einsum('ik,k->i', Iv[m]*Bim[m], MSRX)
    return Phi[None, :] - Phi[:, None]


# ------------------------ lens focal-plane intensity ----------------------
_cosm  = np.cos(np.outer(np.arange(MMAX+1), phi))                 # [m, phi]
_E     = eta[:, None, None]; _Ep = eta[None, :, None]; _CP = np.cos(phi)[None, None, :]
_Atil  = np.sqrt(np.clip(_E*_E + _Ep*_Ep - 2.0*_E*_Ep*_CP, 0.0, None))   # |r'-r''|/a
_geom  = _E*_Ep                                                  # eta*eta' Jacobian


def intensity(C0, cross, chit, use_P=True, use_chi=True):
    """Area-normalized I(x/lambda_e).  use_P / use_chi toggle the two contributions."""
    Ptil = C0[:, :, None] - np.einsum('mij,mp->ijp', cross, _cosm)   # [eta, eta', phi]
    Pfac = np.exp(-Ptil) if use_P else 1.0
    Xfac = np.cos(chit)[:, :, None] if use_chi else 1.0
    base = _geom*Pfac*Xfac
    out  = np.empty(N_X)
    for k, x in enumerate(x_pos):
        out[k] = trapezoid(trapezoid(trapezoid(base*j0(2.0*pi*NA*x*_Atil), phi, axis=2),
                                     eta, axis=1), eta, axis=0)
    out /= 2.0*trapezoid(out, x_pos)                              # area over [-X_NORM, X_NORM] = 1
    return out


def mirror(xp, I):
    """Extend I(x), given for x = xp >= 0, to -xp..xp (the intensity is even in x)."""
    return np.concatenate([-xp[::-1], xp[1:]]), np.concatenate([I[::-1], I[1:]])


# ----------------------- run precompute + per-a assembly ------------------
print(f"lambda_T(300 K) = {LAMBDA_T_UM:.2f} um")
print(f"precomputing B_m on {MMAX+1} x {N_K} = {(MMAX+1)*N_K} mode-matching solves ...")
Bre, Bim, Iv = precompute_Bm()


def _selfcheck():
    """Verify this script's convention matches the imported module's P_m / phi_m.
       (decoherence = Re{B_m}, phase = Im{B_m}).  Warns loudly otherwise."""
    m, jk, i, j, ph = 1, N_K//2, N_ETA//3, (2*N_ETA)//3, pi/2
    k = kgrid[jk]
    ph_mine = _pref[jk]*Iv[m, i, jk]*Bim[m, i, jk]
    ph_ref  = ac.phi_m(m, k, eta[i], BETA, ell_max=ELL, n_gl=NGL, ell_extrap=ELL_EXTRAP)
    Ii, Ij, Bi, Bj = Iv[m, i, jk], Iv[m, j, jk], Bre[m, i, jk], Bre[m, j, jk]
    c = np.cos(m*ph)                                              # fold +-m: sin terms cancel
    P_mine = _wt[m]*_pref[jk]*(Ii*Bi + Ij*Bj - c*Ij*Bi - c*Ii*Bj) # a/lT=0 (coth=1)
    P_ref  = (ac.P_m( m, k, eta[i], ph, eta[j], 0.0, BETA, ell_max=ELL, n_gl=NGL, a_over_lambdaT=0.0,
                      ell_extrap=ELL_EXTRAP)
              + ac.P_m(-m, k, eta[i], ph, eta[j], 0.0, BETA, ell_max=ELL, n_gl=NGL, a_over_lambdaT=0.0,
                       ell_extrap=ELL_EXTRAP))
    ep = abs(ph_mine-ph_ref)/max(abs(ph_ref), 1e-30)
    eP = abs(P_mine-P_ref)/max(abs(P_ref), 1e-30)
    if ep < 1e-6 and eP < 1e-6:
        print(f"  convention self-check OK  (phase {ep:.1e}, decoherence {eP:.1e})")
    else:
        print(f"  *** WARNING: convention mismatch (phase {ep:.1e}, decoherence {eP:.1e}). "
              f"The precomputed B_m disagree with ac.P_m / ac.phi_m.")


_selfcheck()
CHIT = assemble_chi(Bim, Iv)                       # a-independent phase
PRE  = {}
for tag, a_um in A_VALUES_UM.items():
    C0, cross = assemble_P(Bre, Iv, a_um/LAMBDA_T_UM)
    PRE[tag] = (C0, cross)
    print(f"  {tag:>6}: a/lambda_T = {a_um/LAMBDA_T_UM:.3f}")


# %% ====== Figure 1 : focal-plane intensity vs analyzer position, T sweep at a = A_FIX
LS = 18
LW = 3
fig, ax = plt.subplots(figsize=(4.5, 4), constrained_layout=True)
C0r, crossr = PRE[A_DECOMP]                # any entry works: P and chi are switched off
x, I0 = mirror(x_pos, intensity(C0r, crossr, CHIT, use_P=False, use_chi=False))
ax.plot(x, I0, color="k", ls="-", lw=LW, label="no interaction")
colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(A_VALUES_UM)))
for (tag, a_um), c in zip(A_VALUES_UM.items(), colors):
    C0, cross = PRE[tag]
    x, I = mirror(x_pos, intensity(C0, cross, CHIT, use_P=True, use_chi=True))
    ax.plot(x, I, color=c, lw=1.8, label=fr"$T = {tag[:-2]}$ K")
ax.set_xlim(-X_PLOT, X_PLOT); ax.set_ylim(bottom=0.0)
ax.tick_params(labelsize=LS)
fig.savefig(RESULTS / "fig_aperture_lens_asweep.png", dpi=200)
plt.show()
# %% ====== Figure 2 : contribution decomposition at T = A_DECOMP =============
import matplotlib as mpl
coltot=mpl.colors.to_hex(colors[-1])
C0, cross = PRE[A_DECOMP]
variants = [
            ("phase only",       False, True,  "C0",  "-"),
            ("no interaction",   False, False, "k",      "--"),
            ("full effect",      True,  True,  coltot,    "-"),
            ("decoherence only", True,  False, "C8",   ":")
            ]
fig, ax = plt.subplots(figsize=(4.5, 4), constrained_layout=True)
for lab, uP, uX, col, ls in variants:
    x, I = mirror(x_pos, intensity(C0, cross, CHIT, use_P=uP, use_chi=uX))
    ax.plot(x, I, color=col, ls=ls, lw=LW, label=lab)
ax.set_xlim(-X_PLOT, X_PLOT); ax.set_ylim(bottom=0.0); # ax.legend(frameon=False)
ax.tick_params(labelsize=LS)
fig.savefig(RESULTS / "fig_aperture_lens_decomposition.png", dpi=200)
plt.show()

# %%
