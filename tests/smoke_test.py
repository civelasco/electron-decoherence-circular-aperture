"""Smoke test: checks the mode-matching solver and reproduces stored values (about 1 s).
Run from the repository root:  python tests/smoke_test.py   (or: pytest)
-> prints PASS/FAIL per check, exit code 1 on any failure.
Reference values were produced by this same code (NumPy 2.5, SciPy 1.18, Python 3.14).
"""
import sys
import time
import warnings
import numpy as np

from pec_circular_aperture import aperture_coeffs as ac


def run():
    warnings.simplefilter("ignore")
    t0 = time.time()
    fails = []

    def check(name, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not ok:
            fails.append(name)

    def check_close(name, got, ref, tol):
        check(name, abs(got - ref) <= tol*max(1.0, abs(ref)),
              f"{got!r} (reference {ref!r}, tol {tol:g})")

    p = ac.Params(m=1, ell_max=8, k=2.0, beta_v=0.5)
    alpha, A, b, cond = ac.solve_alpha(p)
    rng = np.random.default_rng(0)

    # 1. closed-form coefficients vs brute-force field overlaps (verify() [v1], [v7])
    ok, _ = ac._check_coefficients(p, rng)
    check("coefficient self-test [v1]", ok, "closed form vs overlap")
    ok, _ = ac._check_C_coefficients(p, rng)
    check("external-field C~ self-test [v7]", ok, "C_src vs overlap")

    # 2. boundary-condition residual of the linear solve (verify() [v2])
    r, _ = ac._check_condb_residual(p, alpha)
    check("condition (D6) residual [v2]", r < 1e-6, f"{r:.2e} (< 1e-6)")

    # 3. Q-quadrature density and Q_max cutoff (verify() [v4])
    Qgrid = np.linspace(0.05, 1.5*p.Qlp[-1], 400)
    Qgrid = Qgrid[np.abs(Qgrid - p.k) > 1e-3]
    d_dense, d_qmax = ac._check_numerical_convergence(p, Qgrid)
    check("Q convergence [v4]", d_dense < 1e-4 and d_qmax < 1e-4,
          f"denser quad {d_dense:.1e}, larger Qmax {d_qmax:.1e} (< 1e-4)")

    # 4. regression against stored values
    bp, _ = ac.beta_on_grid(p, alpha, Qgrid)
    check_close("alpha^p_{1,1}", alpha[ac.idx(1, ac.P)],
                -0.0225310979128909+0.039434365521249855j, 1e-8)
    check_close("beta^p(Q_10)", bp[10],
                -0.0005425217895786353+0.0195574081667538j, 1e-8)
    check_close("phi_1(k=0.5, R=0.5)", ac.phi_m(1, 0.5, 0.5, 0.5, ell_max=8),
                -0.00052454612130541, 1e-8)
    check_close("Gamma_1(k=0.5, R=0.5)", ac.Gamma_m(1, 0.5, 0.5, 0.5, ell_max=8),
                3.5856552610579635e-05, 1e-8)

    # 5. ell extrapolation (solve_beta_p(ell_extrap=True)): weights exact on
    #    a + b L^-1/2 + c L^-1, and Re{B_1}(R=0.9, k=0.5) from ell_max = 8 (solves at
    #    8 and 20) vs the ell -> inf limit of a 3-term fit through ell = 50..128.
    #    The plain ell_max = 8 value is ~30% low; the extrapolated one is within 1%.
    Ls = [16, 24, 40]
    w = ac.ell_extrap_weights(Ls)
    synth = sum(wi*(3.0 + 2.0*L**-0.5 + 5.0/L) for wi, L in zip(w, Ls))
    check("ell_extrap_weights exact", abs(synth - 3.0) < 1e-12, f"{synth!r} (exact 3.0)")
    ReB_inf = 0.013663637450960713
    for extrap, tol in ((False, None), (True, 0.02)):
        p, (Q, _qQ, w), bp = ac.solve_beta_p(1, 0.5, 0.5, 8, ell_extrap=extrap)
        rel = ac._B_integral(p, 0.9, Q, w, bp).real/ReB_inf - 1.0
        if extrap:
            check("ell-extrapolated Re B_1 vs ell->inf", abs(rel) < tol,
                  f"rel. error {rel:+.4f} (< {tol:g}; plain ell_max=8: {rel_plain:+.3f})")
        rel_plain = rel
    check_close("Gamma_1(k=0.5, R=0.9, ell_extrap)",
                ac.Gamma_m(1, 0.5, 0.9, 0.5, ell_max=8, ell_extrap=True),
                0.0001837117110961451, 1e-8)

    print(f"\n{len(fails)} failure(s), {time.time() - t0:.1f} s")
    return fails


def test_smoke():
    assert not run()


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
