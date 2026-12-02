# %% ======================================================================
#  Loss probability  Gamma(R,R,w) = sum_m Gamma_m(R,w)
#  -------------------------------------------------------------------------
#       Gamma(R,R,w) = [2 alpha/(pi k beta^2 gamma)] sum_m I_m(muR) Re{B_m(R)}
#  (paper Eq. (21) at R' = R; the bare loss probability -- NO thermal coth factor),
#  Fig. 7(a) of Velasco & Garcia de Abajo, PRB 114, 225402 (2026).
#
#  loss_column() returns the per-order contributions Gamma_m(R,w) as an array
#  indexed by m, and the build step stores Gm[v, R, m, w].  The total is
#  the sum over the m-axis:  G = Gm.sum(axis=2).
#
#  color -> R/a in R_LIST; only the first velocity, VELOCITIES[0], is plotted.
#
#  Only the low-level solver routines of pec_circular_aperture.aperture_coeffs
#  are used; the loss is summed directly below, with no coth factor.
#
#  Note: Gamma(R,R,w) ~ 1/w as w->0 (infrared divergence, ~R-independent), then
#  rolls off for k >~ 0.1-1 where the R/v dependence shows -> log-log axes.
# =========================================================================
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv, iv, kv
from pec_circular_aperture import aperture_coeffs as ac
from pec_circular_aperture.paths import RESULTS
# %% ----------------------- PARAMETERS (edit freely) ----------------------
R_LIST     = np.arange(0,1.0,0.3)       # R/a values  -> distinguished by COLOR
VELOCITIES = [0.7]                      # v/c values (the plots show the first one)

K_MIN, K_MAX, N_K = 1e-3, 10.0, 175       # frequency axis (k = omega a/c)
LOG_X, LOG_Y      = True, True           # log-log (recommended: 1/w divergence + wide range)

ELL_MAX = 30                # multipole truncation in the solve
ELL_EXTRAP = True           # also solve at 2.5*ELL_MAX and extrapolate in ELL_MAX^(-1/2) to remove
                            # the ell-truncation bias (docs/convergence.md); False = plain solve
M_MAX   = 50                # cap on azimuthal orders (ample wherever Gamma is above the floor)
RTOL    = 1e-4              # m-sum convergence tolerance
N_GL    = 32                # Gauss-Legendre points per quadrature panel (the module default;
                            #   16 gives nearly the same result in about half the time)



# %% ----------------------- core computation ------------------------------
def loss_column(k, Rvals, beta_v, ell_max, M_max, rtol, n_gl, full_m=False,
                ell_extrap=ELL_EXTRAP):
    """Per-order loss probability Gamma_m(R,w) for every R in Rvals at frequency k.

    Returns
    -------
    per_m : ndarray, shape (M_max + 1, len(Rvals))
        Row m is the contribution of azimuthal order m to Gamma(R,R,w):
            Gamma_m = 2 * pref * w_m * I_m(mu R) Re{B_m(R)},
        with w_m = 1 for m = 0 and w_m = 2 otherwise (the -m order folded into
        +|m|, since Gamma_{-m} = Gamma_m).  Hence the TOTAL is simply
            Gamma(R,R,w) = per_m.sum(axis=0)
        (Divide rows m >= 1 by 2 if you want the single signed-order value
        rather than the |m| pair.)

    Orders beyond convergence -- or beyond the modified-Bessel overflow at tiny
    k / large m -- are left as zero; they are negligible.  Pass full_m=True to
    disable the early convergence break and fill every order up to M_max (still
    subject to the overflow guard), e.g. to study how Gamma_m decays in m.
    ell_extrap=True removes the ell-truncation bias (see ac.solve_beta_p).

    One solve per order m (reused across all R; R enters only through cheap
    vectorized Bessel evaluations).  The adaptive m-sum -- few orders at low k,
    more near k ~ 10 -- also avoids the modified-Bessel overflow at tiny k.
    """
    Rvals = np.asarray(Rvals, float)
    gamma = 1.0 / np.sqrt(1.0 - beta_v ** 2)
    mu = k / (beta_v * gamma)
    per_m = np.zeros((M_max + 1, Rvals.size))                # one row per azimuthal order m
    acc = np.zeros_like(Rvals)                               # running total (for the rtol test)
    small = 0
    for m in range(M_max + 1):
        if not np.isfinite(kv(m, mu)):
            break
        p, (Q, _qQ, w), bp = ac.solve_beta_p(m, k, beta_v, ell_max, n_gl, ell_extrap=ell_extrap)
        kern = w * Q ** 2 / (Q ** 2 + p.mu ** 2) * bp        # B_m(R) = kern . J_m(QR)
        BR = kern @ jv(m, np.outer(Q, Rvals))                # all R at once
        IR = iv(m, mu * Rvals)
        wm = 1.0 if m == 0 else 2.0                          # +-m fold (Gamma_{-m}=Gamma_m)
        term = wm * IR * BR.real
        per_m[m] = term                                      # row m of the result
        acc = acc + term
        if (not full_m) and np.max(np.abs(term)) < rtol * (np.max(np.abs(acc)) + 1e-300):
            small += 1
            if small >= 2:
                break
        else:
            small = 0
    pref = ac.ALPHA_FS / (np.pi * k * beta_v ** 2 * gamma)
    return 2.0 * pref * per_m                                 # factor 2 of Eq. (21) at R'=R;
                                                             # rows sum to the total Gamma


# %% ----------------------- build Gamma_m(k) for each (v, R) ---------------
kvals = np.logspace(np.log10(K_MIN), np.log10(K_MAX), N_K)
# Gm[velocity index, R index, m index, frequency index]
Gm = np.zeros((len(VELOCITIES), len(R_LIST), M_MAX + 1, N_K))

for vi, bv in enumerate(VELOCITIES):
    for jk, k in enumerate(kvals):
        # loss_column -> (M_MAX+1, nR); transpose to (nR, M_MAX+1) for storage
        Gm[vi, :, :, jk] = loss_column(k, R_LIST, bv, ELL_MAX, M_MAX, RTOL, N_GL).T
    print(f"  v/c = {bv}  done")

# total loss probability G; sum over the m-axis
G = Gm.sum(axis=2)                                            # shape (len(VEL), len(R_LIST), N_K)


# %% ----------------------- plot: total vs frequency ----------------------
LW = 2
LS = 16
fig, ax = plt.subplots(figsize=(3.5, 4))
R_COLORS = plt.cm.inferno(np.linspace(0.1, 0.9, len(R_LIST)))   # sequential: conveys the order in R
for iR, R in enumerate(R_LIST):
    y = G[0, iR, :]
    if LOG_Y:
        y = np.where(y > 0, y, np.nan)                   # mask tiny negative numerical noise
    ax.plot(kvals, y, color=R_COLORS[iR], lw=LW)
ax.plot(kvals,1e-2/kvals,color = 'k', lw = LW-1, ls = '--')   # 1/k guide: low-frequency divergence
if LOG_X:
    ax.set_xscale("log")
if LOG_Y:
    ax.set_yscale("log")
ax.set_xlim(1e-2, K_MAX)
ax.set_ylim(1e-6, 4e-1)
ax.tick_params(labelsize=LS)

fig.tight_layout()
plt.savefig(RESULTS / 'loss_frequency.png',dpi = 400, bbox_inches='tight',transparent=True)
plt.show()


# %% ----------------------- plot: per-order decomposition -----------------
#  The total at one (v, R) broken into its azimuthal orders Gamma_m(k).
#  (Uses the per-order data stored in Gm.)  Edit the selectors below.
VI_SHOW       = 0                       # velocity index to show
IR_SHOW       = len(R_LIST) - 1         # R/a index to show (default: the largest R)
N_ORDERS_SHOW = 5                       # number of leading orders m = 0,1,... to draw

R_show = R_LIST[IR_SHOW]
fig2, ax2 = plt.subplots(figsize=(4, 4))

# total (black) for reference
tot = G[VI_SHOW, IR_SHOW, :]

# individual orders (sequential colormap in m)
m_colors = plt.cm.viridis(np.linspace(0.0, 0.95, N_ORDERS_SHOW))
for m in range(min(N_ORDERS_SHOW, M_MAX + 1)):
    ym = Gm[VI_SHOW, IR_SHOW, m, :]
    if LOG_Y:
        ym = np.where(ym > 0, ym, np.nan)               # log axis: hide <= 0 entries
    ax2.plot(kvals, ym, color=m_colors[m], lw=LW, label=f'm = {m}')
ax2.plot(kvals, np.where(tot > 0, tot, 1e-20), color='k', lw=LW+0.5, ls='--', label='total')

if LOG_X:
    ax2.set_xscale("log")
if LOG_Y:
    ax2.set_yscale("log")
ax2.set_xlim(1e-2, K_MAX)
ax2.set_ylim(1e-6, 4e-1)
ax2.tick_params(labelsize=LS)

fig2.tight_layout()
plt.savefig(RESULTS / 'loss_frequency_per_m.png', dpi=400, bbox_inches='tight', transparent=True)
plt.show()
