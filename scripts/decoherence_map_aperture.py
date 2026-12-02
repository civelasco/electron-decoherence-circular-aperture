# %% ========================================================================
#  Frequency-integrated decoherence of a circular PEC aperture
#  (paper Eq. (22)): Figs. 7(c)-(g) of Velasco & Garcia de Abajo,
#  PRB 114, 225402 (2026).
#  ---------------------------------------------------------------------------
#  Colormaps of the decoherence probability P(R,R') for the CENTER-REFERENCE
#  two-path configuration:  one path fixed at the hole center  R' = 0, the
#  other path at radius R (azimuth arbitrary),  v = 0.5 c,  as a function of
#      x-axis : a / lambda_T   (temperature; top axis = hole radius a at 300 K)
#      y-axis : R/a   in [0,1]      (position of the moving path)
#
#  Because one path sits at R'=0 the relative azimuth drops out (a point at the
#  center has no azimuthal structure), so P is phi-independent.  All orders m
#  contribute:
#
#      P(R,0) = sum_{m} P^(m)(R)
#        P^(m)(R) = 2 g_m(R)                                     (m >= 1)
#        P^(0)(R) = int_0^inf dk [alpha/(pi k beta^2 gamma)] coth(...)
#                        [I_0(mu R) - 1] [Re{B_0(R)} - Re{B_0(0)}]
#        g_m(R)   = int_0^inf dk [alpha/(pi k beta^2 gamma)] coth(...)
#                        I_m(mu R) Re{B_m(R)} ,
#  with mu = k/(beta gamma), k = omega a/c, coth = coth(k/(4 pi a/lambda_T)),
#  and B_m the mode-matching coefficient from pec_circular_aperture.aperture_coeffs.
#
#  Why the cross terms drop for m != 0:  the general P_m bracket carries
#  I_m(mu R') and B_m(R') on its two cross terms; at R'=0 both I_m(0)=0 and
#  B_m(0)=0 for m != 0, leaving only the self term I_m(mu R) Re{B_m(R)}
#  (doubled by +-m -> factor 2).  For m=0, I_0(0)=1 and B_0(0)!=0 survive and
#  the bracket collapses to [I_0(mu R)-1][Re{B_0(R)} - Re{B_0(0)}].  Both forms
#  vanish at R=0, as they must for coincident paths.
#
#  Panels of paper Fig. 7:  (c) m = 0 ,  (d) m = 1 ,  (e) m = 2 ,  (f) m = 3 ,
#  (g) full sum.
#
#  Unlike the cylindrical hole of the paper, there is NO L/a factor (a thin
#  aperture has no length), so P is plotted directly.  The decoherence is
#  intrinsically of order alpha.
#  B_m(R,k) and I_m(mu R) are a-independent: a enters ONLY through coth, so we
#  solve the mode-matching ONCE on the (R,k) grid and reuse it for every a/l_T
#  -- the colormap resolution in both axes is therefore essentially free.
#
# ===========================================================================
# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv, iv
from pec_circular_aperture import aperture_coeffs as ac
from pec_circular_aperture.paths import RESULTS
from matplotlib.colors import LogNorm
# %%
pi = np.pi

# ----------------------------- fixed physics ------------------------------
BETA  = 0.5                                  # electron velocity  v / c
GAMMA = 1.0/np.sqrt(1.0-BETA**2)
HBARC_EVUM = 0.1973269804                    # hbar c   [eV um]
KT_300     = 8.617333262e-5*300.0            # k_B T at 300 K  [eV]
LAMBDA_T_UM = 2.0*pi*HBARC_EVUM/KT_300       # thermal wavelength  ~ 47.96 um

# --------------------------- numerics (edit freely) -----------------------
ORDERS = list(range(0, 24, 1))   # azimuthal orders summed for the full-sum panel 7(g):
                                 # m = 0,1,2,...,23 (m = 0,1,2,3 are also shown
                                 # individually).  Converged to <~0.2% even near the rim;
                                 # the solve cost rises steeply with m, so raise the cutoff
                                 # only if you push R/a very close to 1.
N_R    = 200                     # grid in R/a                [y-axis]
N_AOT  = 300                     # grid in a/lambda_T          [x-axis]
N_K    = 44                      # frequency nodes  k = omega a/c (log-spaced)
ELL    = 10                      # multipole truncation in the mode-matching solve
ELL_EXTRAP = True                # also solve at 2.5*ELL and extrapolate in ELL^(-1/2) to remove
                                 # the ell-truncation bias (docs/convergence.md); False = plain
                                 # solve at ELL
NGL    = 16                      # Gauss-Legendre nodes per quadrature panel
K_MIN, K_MAX = 1.0e-3, 40.0

R_MAX   = 0.99                   # plot R/a up to here (R/a -> 1 is the singular rim)

R_grid   = np.linspace(0.0, R_MAX, N_R)              # R/a
aoT_grid = np.logspace(-3, 3, N_AOT)      # a / lambda_T
t_k      = np.linspace(np.log(K_MIN), np.log(K_MAX), N_K); kgrid = np.exp(t_k)


# ----------- precompute  Re{B_m(R,k)}  and  I_m(mu R)  (a-independent) ------
def precompute():
    mu  = kgrid/(BETA*GAMMA)
    Bre = np.zeros((len(ORDERS), N_R, N_K))          # Re{B_m} -> decoherence
    Iv  = np.zeros_like(Bre)                         # I_m(mu R)
    for im, m in enumerate(ORDERS):
        for jk, k in enumerate(kgrid):
            p, (Q, _qv, w), bp = ac.solve_beta_p(m, k, BETA, ELL, NGL, ell_extrap=ELL_EXTRAP)
            B = (w*Q**2/(Q**2+p.mu**2)*bp) @ jv(m, np.outer(Q, R_grid))   # B_m(R), all R
            Bre[im, :, jk] = B.real
            Iv [im, :, jk] = iv(m, mu[jk]*R_grid)
    return Bre, Iv


# trapezoid rule on the uniform ln-k grid:  int dk f = int d(ln k) k f ~ sum_k _wtrap k f.
# MSRP below also includes the prefactor _pref and the coth factor.
_dt    = t_k[1]-t_k[0]
_wtrap = np.full(N_K, _dt); _wtrap[0] *= 0.5; _wtrap[-1] *= 0.5
_pref  = ac.ALPHA_FS/(pi*kgrid*BETA**2*GAMMA)        # alpha/(pi k beta^2 gamma)


def per_order_maps(Bre, Iv):
    """Return dict {m: P^(m)[R, a/l_T]} and the full sum P[R, a/l_T] for the
       CENTER-REFERENCE geometry  R' = 0.

           P^(m>=1)(R) = 2 g_m(R)                                    (+-m doubling)
           P^(0)(R)    = int dk pref coth [I_0(muR)-1][Re{B_0(R)} - Re{B_0(0)}]
           g_m(R)      = int dk pref coth  I_m(muR) Re{B_m(R)}
       The R=0 row of the grid carries Re{B_0(0)} (J_m(0)=delta_m0), so no extra
       solve is needed; both P^(m) vanish at R=0 (coincident paths)."""
    # coth(k / (4 pi a/l_T)) for every (k, a/l_T);  a/l_T = 0 -> coth = 1 (T=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        arg  = kgrid[:, None]/(4.0*pi*aoT_grid[None, :])
        coth = np.where(aoT_grid[None, :] > 0.0, 1.0/np.tanh(arg), 1.0)
    MSRP = (_wtrap*kgrid*_pref)[:, None]*coth         # [k, a/l_T]
    Pm = {}
    Pfull = np.zeros((N_R, N_AOT))
    for im, m in enumerate(ORDERS):
        if m == 0:
            # center-reference m=0 kernel [R, k]:  (I_0(muR)-1)(Re{B_0(R)} - Re{B_0(0)})
            kern  = (Iv[im] - 1.0)*(Bre[im] - Bre[im][0:1, :])   # R=0 row -> 0
            Pm[m] = kern @ MSRP                                   # weight 1 (no +-m twin)
        else:
            g     = (Iv[im]*Bre[im]) @ MSRP                       # [R, a/l_T]
            Pm[m] = 2.0*g                                         # +-m doubling
        Pfull += Pm[m]
    return Pm, Pfull


def _selfcheck(Bre, Iv):
    """Verify the P^(m) assembled here (R'=0 geometry) matches the folded module
       integral ac.P_m at one (R, a/l_T), for a few even and odd orders.
       The module's second path is placed at R2=0 (phi is irrelevant there)."""
    from scipy.integrate import trapezoid
    iR, aoT = N_R//2, 5.0
    coth = 1.0/np.tanh(kgrid/(4.0*pi*aoT))
    meas = _wtrap*kgrid*_pref*coth                    # discrete  int dk (.)  measure
    for m in (0, 1, 2, 3):
        if m not in ORDERS:
            continue
        im = ORDERS.index(m)
        if m == 0:
            kern   = (Iv[im, iR, :] - 1.0)*(Bre[im, iR, :] - Bre[im, 0, :])
            P_mine = np.sum(meas*kern)
            tot = np.array([ac.P_m(0, k, R_grid[iR], 0.0, 0.0, 0.0, BETA,
                                   ell_max=ELL, n_gl=NGL, a_over_lambdaT=aoT,
                                   ell_extrap=ELL_EXTRAP)
                            for k in kgrid])
        else:
            P_mine = 2.0*np.sum(meas*Iv[im, iR, :]*Bre[im, iR, :])
            tot = np.array([ac.P_m(m, k, R_grid[iR], 0.0, 0.0, 0.0, BETA,
                                   ell_max=ELL, n_gl=NGL, a_over_lambdaT=aoT,
                                   ell_extrap=ELL_EXTRAP)
                          + ac.P_m(-m, k, R_grid[iR], 0.0, 0.0, 0.0, BETA,
                                   ell_max=ELL, n_gl=NGL, a_over_lambdaT=aoT,
                                   ell_extrap=ELL_EXTRAP)
                            for k in kgrid])
        P_ref = trapezoid(tot*kgrid, t_k)
        rel = abs(P_mine-P_ref)/max(abs(P_ref), 1e-30)
        msg = "OK" if rel < 1e-6 else "*** WARNING (config mismatch?)"
        print(f"  m={m} self-check at R/a={R_grid[iR]:.2f}, a/l_T={aoT}: "
              f"mine={P_mine:+.4e} ref={P_ref:+.4e}  rel={rel:.1e}  {msg}")


# %%
# ------------------------------- run ----------------------------------------
print(f"lambda_T(300 K) = {LAMBDA_T_UM:.2f} um")
print(f"precomputing B_m on {len(ORDERS)} x {N_K} = {len(ORDERS)*N_K} mode-matching solves "
      f"(m = {ORDERS[0]}..{ORDERS[-1]}) ...")
Bre, Iv = precompute()
_selfcheck(Bre, Iv)
PM, PFULL = per_order_maps(Bre, Iv)
# %%
PFULL = np.where(PFULL>0,PFULL,1e-20)
VMAX = 2      # PFULL peaks at ~1.86 near the rim (a/l_T ~ 100); VMAX=2 avoids saturation
VMIN = 1e-4   # clip the low-signal sea; the bright rim/high-T region sits well above this
# small-panel helper: bare tiled panel (shared colorbar/labels live on panel 7(g))
LS = 16
cmap = 'viridis'
def small_panel(Z, fname):
    Z = np.where(Z > 0, Z, 1e-20)
    fig, ax = plt.subplots(figsize=(1.8, 2), constrained_layout=True)
    ax.pcolormesh(aoT_grid, R_grid, Z, shading="auto", cmap=cmap,
                  norm=LogNorm(vmin=VMIN, vmax=VMAX))
    ax.tick_params(labelsize=LS-1)
    ax.set_xlim(.3e-2,5e2)
    ax.set_xscale('log')
    ax.set_xticks([1e-2, 1, 1e2])
    ax.set_yticks([0.25, 0.5, 0.75])
    fig.savefig(RESULTS / fname, dpi=400, transparent=True)
    plt.show()

# %% ====== Panel 7(c) : m = 0 contribution=================================
small_panel(PM[0], "fig_aperture_decomap_m0.png")

# %% ====== Panel 7(d) : m = 1 contribution=================================
small_panel(PM[1], "fig_aperture_decomap_m1.png")

# %% ====== Panel 7(e) : m = 2 contribution=================================
small_panel(PM[2], "fig_aperture_decomap_m2.png")

# %% ====== Panel 7(f) : m = 3 contribution=================================
small_panel(PM[3], "fig_aperture_decomap_m3.png")

# %% ====== Check    : m = 4 contribution ==================================
small_panel(PM[4], "fig_aperture_decomap_m4.png")


# %% ====== Panel 7(g) : full sum over m====================================
fig, ax = plt.subplots(figsize=(4.4, 4), constrained_layout=True)
pcm = ax.pcolormesh(aoT_grid, R_grid, PFULL, shading="auto", cmap=cmap,
                    norm=LogNorm(vmin=VMIN, vmax=VMAX))
cb  = fig.colorbar(pcm, ax=ax,extend='both')
cb.ax.tick_params(labelsize = LS)
ax.set_xscale('log')
ax.set_xticks([1e-2,1,1e2])
ax.set_yticks([0.25,0.5,0.75])
secax = ax.secondary_xaxis(
    "top",
    functions=(lambda x: x * LAMBDA_T_UM, lambda x: x / LAMBDA_T_UM))
secax.tick_params(labelsize=LS)
secax.set_xticks([0.5,5,50,500],['0.5','5','50','500'])
ax.tick_params(labelsize = LS)
fig.savefig(RESULTS / "fig_aperture_decomap_full.png", dpi=250,transparent = True)
plt.show()

# %%
