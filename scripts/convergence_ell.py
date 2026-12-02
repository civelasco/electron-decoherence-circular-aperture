# ===========================================================================
#  Convergence of the mode-matching solve in ell_max (docs/convergence.md).
#
#  Relative error of Re{B_1}(R, k), the quantity behind the decoherence and loss
#  (paper Eqs. (21)-(22)), against the ell -> infinity limit, for
#    - the plain ell_max-truncated solve, whose error decays only as ell_max^(-1/2)
#      because of the rho^(-1/2) field singularity at the rim, and
#    - the default two-point extrapolation (solves at ell_max and 2.5 ell_max).
#  The limit comes from a three-point fit through ell = 50, 80, 128, the same
#  reference as tests/smoke_test.py.  Dimensionless units: a = c = 1.
#  Runs in about 5 s.
# ===========================================================================
# %%
import warnings
import numpy as np
import matplotlib.pyplot as plt
from pec_circular_aperture import aperture_coeffs as ac
from pec_circular_aperture.paths import RESULTS

warnings.simplefilter("ignore")

# ----------------------------- parameters ---------------------------------
M      = 1                       # azimuthal order
K      = 0.5                     # frequency k = omega a / c
R      = 0.9                     # path radius R / a
BETA   = 0.5                     # electron velocity v / c
ELL_PLAIN  = [4, 6, 8, 10, 12, 16, 20, 24, 30, 40, 50, 60]   # plain solves
ELL_EXTRAP = [4, 6, 8, 10, 12, 16, 20, 24, 30, 40]           # extrapolated (largest solve 2.5x)
REF_ELL, REF_RATIOS = 50, (1.6, 2.56)   # reference fit through ell = 50, 80, 128


# --------------------------- computation ----------------------------------
def re_B(ell_max, ell_extrap=False, ell_ratios=ac.ELL_RATIOS):
    """Re{B_M}(R, K) from one (possibly extrapolated) solve (paper Eq. (20); dimensionless)."""
    p, (Q, _qQ, w), bp = ac.solve_beta_p(M, K, BETA, ell_max, ell_extrap=ell_extrap,
                                         ell_ratios=ell_ratios)
    return ac._B_integral(p, R, Q, w, bp).real


def relative_errors(ref):
    """|Re{B} / ref - 1| for the plain and the extrapolated solves, as two arrays."""
    plain = np.array([abs(re_B(L) / ref - 1.0) for L in ELL_PLAIN])
    extrap = np.array([abs(re_B(L, ell_extrap=True) / ref - 1.0) for L in ELL_EXTRAP])
    return plain, extrap


# %%
ref = re_B(REF_ELL, ell_extrap=True, ell_ratios=REF_RATIOS)
print(f"Re B_{M}(R={R}, k={K}): ell -> inf limit {ref:.10e}")
err_plain, err_extrap = relative_errors(ref)
for L, e in zip(ELL_PLAIN, err_plain):
    print(f"  plain  ell_max = {L:3d}: {100 * e:6.2f}%")
for L, e in zip(ELL_EXTRAP, err_extrap):
    print(f"  extrap ell_max = {L:3d}: {100 * e:6.2f}%")


# %% ------------------------------ plot ------------------------------------
COL_PLAIN, COL_EXTRAP = "0.35", "#1f77b4"
fig, ax = plt.subplots(figsize=(4.6, 3.6), constrained_layout=True)
ax.loglog(ELL_PLAIN, err_plain, "o-", color=COL_PLAIN, ms=4)
ax.loglog(ELL_EXTRAP, err_extrap, "s-", color=COL_EXTRAP, ms=4)
# labels next to their curves, in the curve's colour (no legend); the plain curve
# follows ell_max^(-1/2) so closely that a separate guide line would hide it
ax.text(ELL_PLAIN[-1] * 1.08, err_plain[-1], "plain\n" + r"$\propto \ell_{\max}^{-1/2}$",
        color=COL_PLAIN, va="center")
ax.text(ELL_EXTRAP[-1] * 1.08, err_extrap[-1], "extrapolated", color=COL_EXTRAP, va="center")
ax.set_xlim(3.5, 140)
ax.set_xticks([4, 10, 30, 100], ["4", "10", "30", "100"])
ax.set_yticks([1e-3, 1e-2, 1e-1], ["0.1%", "1%", "10%"])
ax.set_xlabel(r"$\ell_{\max}$")
ax.set_ylabel(r"relative error of $\mathrm{Re}\{B_1\}$")
ax.set_title(rf"$m={M}$, $\omega a/c={K}$, $R/a={R}$, $v={BETA}c$", fontsize=10)
fig.savefig(RESULTS / "convergence_ell.png", dpi=200)
plt.show()
