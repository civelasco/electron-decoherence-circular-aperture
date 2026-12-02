# %% ========================================================================
#  CELL 1 -- setup
#  Color map of the decoherence-probability frequency integrand (converged
#  m-sum)  sum_m P_m(k, R, R'=0)  over the (k, R/a) plane: Fig. 7(b) of
#  Velasco & Garcia de Abajo, PRB 114, 225402 (2026) ("paper").
#  -------------------------------------------------------------------------
#       horizontal axis : k = omega a / c
#       vertical   axis : R / a
#       fixed           : R' = 0 ,  a/lambda_T ,  v = 0.5 c
#  Because R' = 0 sits on the axis, the result is independent of phi - phi'
#  (rotational invariance), so the azimuth never enters.
#
#  MODULAR PIPELINE -- the expensive mode-matching solve depends only on (m,k),
#  NOT on R or temperature, so the work is split into independent stages:
#     Cell 2  matrix inversion       -> spectral density S_m(Q,k)   [no R, no T]
#     Cell 3  R / R' dependence       -> T=0 integrand  Z0(R,k)       [no T]
#     Cell 4  temperature dependence  -> Z(R,k) = Z0 * coth           (just * coth)
#  Re-run only the stage whose parameter you change: a finer R grid needs Cell 3
#  only; a different a/lambda_T needs only the (trivial) Cell 4 -- neither
#  re-does the solves.
#
#  Same convention as aperture_coeffs.P_m (paper Eq. (22)): the
#  decoherence involves Re{B_m}.  The frequency integrand is positive, and the
#  plot shows Z directly.
# =========================================================================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.special import jv, iv, kv
from pec_circular_aperture import aperture_coeffs as ac
from pec_circular_aperture.paths import RESULTS


# ----------------------------- PARAMETERS (edit freely) -------------------
BETA_V     = 0.5             # electron velocity  v / c
A_LAMBDA_T = 10.0            # a / lambda_T  (temperature) of the plot

K_MIN, K_MAX, N_K = 1e-6, 5  , 180      # frequency axis  k = omega a/c
R_MIN, R_MAX, N_R = 0.0,  1.0,  180     # R/a axis (linear)

ELL_MAX = 17                # multipole truncation in the solve
ELL_EXTRAP = True           # also solve at 2.5*ELL_MAX and extrapolate in ELL_MAX^(-1/2) to remove
                            # the ell-truncation bias (docs/convergence.md); False = plain solve
M_MAX   = 200               # hard cap on azimuthal orders summed
RTOL    = 1e-4              # adaptive m-sum tolerance (probed at R = R_MAX)

CMAP        = "inferno"
COLOR_LOG   = True          # log color scale (integrand spans many decades)

GAMMA = 1.0 / np.sqrt(1.0 - BETA_V ** 2)

kvals = np.linspace(K_MIN, K_MAX, N_K)
Rvals = np.linspace(R_MIN, R_MAX, N_R)


def coth_factor(k, aLT):
    """Thermal factor coth(k / (4 pi a/lambda_T)); 1 at T = 0."""
    return 1.0 if aLT == 0.0 else 1.0 / np.tanh(k / (4.0 * np.pi * aLT))


# %% ========================================================================
#  CELL 2 -- MATRIX INVERSION   (the expensive stage; no R map, no temperature)
#  For each (m, k): solve the mode-matching and store the spectral density
#      S_m(Q,k) = w_Q * Q^2/(Q^2+mu^2) * beta_m(Q)     (so B_m(R)=sum_Q S_m J_m(QR)).
#  The adaptive order count is set here by a single-radius probe at R = R_MAX:
#  the per-order contribution is monotonic in R, so its max sits at R_MAX and
#  this stop is identical to a full-grid max -- but costs one Bessel eval, not
#  the whole column.  Densities are kept as ragged lists [jk][m] (m = 0..m_used,
#  Q-grid depends on (m,k)).
# ===========================================================================
print(f"CELL 2: matrix inversion over {N_K} k-columns (adaptive m, cap {M_MAX}) ...")
QG    = [None] * N_K           # QG[jk][m] : Q nodes for order m at column jk
SD    = [None] * N_K           # SD[jk][m] : spectral density S_m(Q,k)
MUSED = np.zeros(N_K, int)

for jk, k in enumerate(kvals):
    mu   = k / (BETA_V * GAMMA)
    pref = ac.ALPHA_FS / (np.pi * k * BETA_V ** 2 * GAMMA)
    Qs, Ss = [], []
    running = 0.0; small = 0; B0i = 0.0       # running total / Re{B_0(0)}, probed at R_MAX
    for m in range(M_MAX + 1):
        if not np.isfinite(kv(m, mu)):
            break                                       # K_m(mu) overflow (tiny k, large m)
        p, (Q, _qQ, w), bp = ac.solve_beta_p(m, k, BETA_V, ELL_MAX, ell_extrap=ELL_EXTRAP)
        S = w * Q ** 2 / (Q ** 2 + p.mu ** 2) * bp      # spectral density S_m(Q,k)
        Qs.append(Q); Ss.append(S)
        if m == 0:
            B0i = S.sum().real                          # Re{B_0(0)}  (B_m(0) = 0 for m >= 1)
        # adaptive-stop probe at R = R_MAX:
        BRi  = (S @ jv(m, Q * R_MAX)).real
        I0   = 1.0 if m == 0 else 0.0
        b0i  = B0i if m == 0 else 0.0
        wm   = 1.0 if m == 0 else 2.0                   # +-m fold (P_{-m}=P_m at R'=0)
        contrib = wm * pref * (iv(m, mu * R_MAX) - I0) * (BRi - b0i)
        running += contrib
        if abs(contrib) < RTOL * (abs(running) + 1e-300):
            small += 1
            if small >= 2:
                break
        else:
            small = 0
    QG[jk] = Qs; SD[jk] = Ss; MUSED[jk] = len(Ss) - 1
    if jk % 8 == 0 or jk == N_K - 1:
        print(f"  col {jk + 1:3d}/{N_K}   k = {k:.2e}   m_used = {MUSED[jk]:2d}")
print("        done.")


# %% ========================================================================
#  CELL 3 -- R / R' DEPENDENCE   (cheap; depends on Rvals, no temperature)
#  Contract the stored densities with J_m(Q R) over the whole R column and sum
#  the orders to get the T = 0 integrand
#      Z0(R,k) = sum_m wm * pref * (I_m(muR) - I_m(0)) * (Re{B_m(R)} - Re{B_m(0)}),
#  with the R' = 0 reduction  B_m(0)=0, I_m(0)=0 for m>=1  (so the subtracted
#  terms survive only for m=0).
# ===========================================================================
print(f"CELL 3: adding R/R' dependence on a {N_R}-point R/a grid ...")
Z0 = np.zeros((N_R, N_K))                                # rows = R/a, cols = k
for jk in range(N_K):
    mu   = kvals[jk] / (BETA_V * GAMMA)
    pref = ac.ALPHA_FS / (np.pi * kvals[jk] * BETA_V ** 2 * GAMMA)
    B0i  = SD[jk][0].sum().real  # Re{B_0(0)}
    col  = np.zeros(N_R)
    for m in range(len(SD[jk])):
        BRi = (SD[jk][m] @ jv(m, np.outer(QG[jk][m], Rvals))).real   # Re{B_m(R)}, all R
        I0  = 1.0 if m == 0 else 0.0
        b0i = B0i if m == 0 else 0.0
        wm  = 1.0 if m == 0 else 2.0
        col += wm * pref * (iv(m, mu * Rvals) - I0) * (BRi - b0i)
    Z0[:, jk] = col
print("        done.")

# %% ====== CELL 4 : temperature dependence =====================================
Z = Z0 * np.array([coth_factor(k, A_LAMBDA_T) for k in kvals])[None, :]
# %% ====== CELL 5 : plot ======================================================
LS = 16
Zplot = np.where(Z>0,Z,1e-20)
fig, ax = plt.subplots(figsize=(2.75, 4))
vmax  = 1e-1
vmin  = 1e-5
if COLOR_LOG:
    zzplot = np.clip(Zplot, vmin, vmax)
    pcm = ax.pcolormesh(kvals, Rvals, zzplot, cmap=CMAP,
                        norm=LogNorm(vmin=vmin, vmax=vmax), shading="gouraud")
else:
    pcm = ax.pcolormesh(kvals, Rvals, Z, cmap=CMAP, shading="gouraud")

ax.set_xlim(0, K_MAX); ax.set_ylim(R_MIN, R_MAX)
ax.set_yticks([0,0.5,1]); ax.set_xticks([0,2,4])

ax.tick_params(labelsize=LS)
cb = fig.colorbar(pcm, ax=ax,extend='both',orientation='horizontal'
                  ,location='top',shrink=1, aspect=14,)
cb.ax.set_xticks([1e-5,1e-3,1e-1])
cb.ax.tick_params(labelsize=LS)
fig.tight_layout()
plt.savefig(RESULTS / 'kandR.png', dpi=400, bbox_inches='tight', transparent=True)
plt.show()

