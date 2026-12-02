# Changelog

## 1.0.0 (2026-12-01)

First public version. It accompanies C. I. Velasco and F. J. García de Abajo, Phys. Rev. B **114**, 225402 (2026).

- Mode-matching solver for a circular aperture in a thin PEC film (`pec_circular_aperture.aperture_coeffs`), with a built-in verification suite (`verify()`).
- Per-order observables `P_m`, `phi_m` and `Gamma_m`, an optional ℓ_max extrapolation (`ell_extrap=True`) and a Richardson correction of the Q_max tail.
- Scripts for Figs. 7(a)–7(g) of the paper and for the aperture lens intensity (Fig. S3 of the Supplemental Material). They use the ℓ_max extrapolation by default (`ELL_EXTRAP = True`); set it to `False` for the plain truncation.
- A convergence figure (`scripts/convergence_ell.py`) comparing the plain and extrapolated solves.
- Smoke test with stored reference values, and continuous integration.
