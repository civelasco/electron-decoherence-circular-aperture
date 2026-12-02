# Free-electron decoherence near a circular aperture

[![tests](https://github.com/civelasco/electron-decoherence-circular-aperture/actions/workflows/tests.yml/badge.svg)](https://github.com/civelasco/electron-decoherence-circular-aperture/actions/workflows/tests.yml)

A mode-matching model of how a circular hole in a thin perfect-electric-conductor (PEC) film destroys the quantum coherence of a fast electron passing through it.

A beam electron that travels through the hole couples to the electromagnetic modes of the aperture. Thermal and vacuum fluctuations of those modes give two electron paths at different radii different "which-path" information, so their interference loses contrast. This repository computes the decoherence probability $`P(R, R')`$, the single-path phase, the energy-loss probability and the focal-plane intensity of an electron lens behind the aperture.

This is the code behind the circular-aperture results (Sec. IV, Appendix D and Fig. 7) of

> C. I. Velasco and F. J. García de Abajo, "Electron decoherence in cylindrical holes and circular apertures", [Phys. Rev. B **114**, 225402 (2026)](https://doi.org/10.1103/dxbg-9bs6).

![Frequency-integrated decoherence probability](results/fig_aperture_decomap_full.png)

*Decoherence probability $`P(R, 0)`$ between a path at radius $`R`$ and one on the hole axis ($`v = 0.5c`$). Horizontal axis: $`a/\lambda_T`$ (bottom), equivalent hole radius $`a`$ in µm at 300 K (top). Vertical axis: $`R/a`$.*

## In plain terms

Electron microscopes use electrons as waves. Many of their most sensitive techniques, such as electron holography, work by splitting an electron's wave into two parts that travel along different paths and then letting them interfere. This only works while the two parts stay *coherent*, that is, while nothing in the environment can tell which path the electron took.

Any object at room temperature is surrounded by weak, fluctuating electromagnetic fields, the same thermal fields that make warm objects glow in the infrared. When an electron passes near a metal edge, it exchanges tiny amounts of energy with these fields, and the exchange depends on where exactly the electron passed. That leaves a faint record of the path, and the interference fades. This loss of coherence is called *decoherence*.

This code calculates how much decoherence a circular hole in a thin metal film causes. It does this for any electron path through the hole, any temperature and any hole size. In short, decoherence is stronger at higher temperature, for larger holes, for paths farther apart and for paths close to the hole's edge. For example, behind a hole 0.5 mm in radius at room temperature, an electron lens loses about 10% of the peak brightness of its focused spot because of this effect. The results help to choose apertures and operating temperatures that keep electron beams coherent.

## What the code does

- **Mode matching inside and outside the hole.** For each azimuthal order $`m`$ and frequency $`k = \omega a/c`$, the field inside the aperture is expanded in standing waves (coefficients $`\alpha^\sigma_{m\ell}`$, $`\sigma \in \{p, s\}`$) and the field outside in a continuum of radial waves ($`\beta^\sigma_{mQ}`$). Matching the tangential fields gives a truncated linear system $`A \cdot \alpha = b`$, which is solved for $`\alpha`$; $`\beta`$ then follows on any $`Q`$ grid.
- **Built-in verification.** `verify()` checks every closed-form coefficient against a brute-force field overlap, the residual of the boundary condition on an independent grid, convergence in $`\ell_{\max}`$, quadrature density and $`Q_{\max}`$, the $`m = 0`$ decoupling of the $`s`$ polarisation, and the matrix conditioning.
- **Observables per azimuthal order.** `P_m`, `phi_m` and `Gamma_m` return the decoherence, phase and loss integrands for a signed order $`m`$. The scripts evaluate the same expressions directly from the solver output, sum them over $`m`$ and, for the decoherence and the phase, integrate over frequency. Only the decoherence carries the thermal factor $`\coth[k/(4\pi a/\lambda_T)]`$. [docs/theory.md](docs/theory.md) lists these formulas in the code's dimensionless variables, with the paper's equation numbers.
- **Converged results.** The field singularity at the rim makes the plain solve converge only as $`\ell_{\max}^{-1/2}`$, so for $`k \lesssim 1`$ it is still 11–41% low at $`\ell_{\max} = 16`$–30. The default $`\ell`$-extrapolation brings this down to about 0.3–3% for $`m \leq 3`$, and a Richardson correction of the $`Q_{\max}`$ tail reduces the cutoff error from $`10^{-3}`$ to $`10^{-6}`$–$`10^{-5}`$. See [docs/convergence.md](docs/convergence.md).

The tangential field diverges as $`\rho^{-1/2}`$ at the sharp rim, so $`\alpha_\ell`$ decays only as $`\ell^{-1/2}`$. As a result $`B_m`$ converges as $`B_\infty + C_1 \ell_{\max}^{-1/2} + C_2 \ell_{\max}^{-1}`$. For $`m \geq 1`$ and $`k \lesssim 1`$, $`\mathrm{Re}\{B_m\}`$, which drives decoherence and loss, is still 15–41% low at $`\ell_{\max} = 16`$ and 11–31% low at $`\ell_{\max} = 30`$, and the error grows with $`m`$. $`\mathrm{Im}\{B_m\}`$, which gives the phase, is 5–10% low. Raising $`\ell_{\max}`$ alone converges very slowly. `solve_beta_p(..., ell_extrap=True)`, or the `ell_extrap` flag of `P_m`, `phi_m` and `Gamma_m`, also solves at $`2.5\,\ell_{\max}`$ and Richardson-extrapolates in $`\ell^{-1/2}`$. At $`\ell_{\max} = 16`$ and $`k \lesssim 1`$ this leaves about 0.3% for $`m = 1`$, 1.5% for $`m = 3`$ and 10% for $`m = 12`$. The scripts use this extrapolation by default (`ELL_EXTRAP = True` at the top of each script).

The $`Q`$ integrals have a $`Q^{-3}`$ tail, so cutting them at $`Q_{\max}`$ leaves an error $`\propto Q_{\max}^{-2}`$. By default the grid runs to $`2Q_{\max}`$ and the outer half is weighted by 4/3. This Richardson step cancels the leading term and brings the cutoff error in $`\beta`$ from about $`10^{-3}`$ to $`10^{-6}`$–$`10^{-5}`$. Set `Params(tail_richardson=False)` for the plain cut, which makes each solve 1.5–1.8 times faster.

[docs/convergence.md](docs/convergence.md) has the convergence studies.

## Repository layout

```
├── src/pec_circular_aperture/
│   ├── aperture_coeffs.py          mode-matching solver, verify(), P_m / phi_m / Gamma_m
│   └── paths.py                    where the scripts write figures (results/)
├── scripts/                        analysis scripts, run as # %% cells or end to end
│   ├── convergence_ell.py          error of Re{B_1} vs ℓ_max, plain and extrapolated (~5 s)
│   ├── decoherence_colormap.py     frequency integrand  sum_m P_m(k, R, 0)  over (k, R/a)
│   ├── decoherence_map_aperture.py frequency-integrated P(R, 0) vs a/λ_T, total and per m
│   ├── lens_intensity_aperture.py  electron-lens focal-plane intensity, temperature sweep
│   └── loss_spectra.py             loss probability Γ(R, R, ω), total and per m
├── docs/
│   ├── theory.md                   formulas evaluated by the code, with the paper's equation numbers
│   └── convergence.md              Q_max and ℓ_max convergence
├── tests/smoke_test.py             solver self-checks + stored reference values (~1 s)
├── results/                        figures written by the scripts
├── CITATION.cff                    how to cite (read by GitHub's "Cite this repository")
└── CHANGELOG.md
```

## Installation

Requires Python ≥ 3.10 with NumPy, SciPy and Matplotlib.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

The editable install (`-e`) lets the scripts import `pec_circular_aperture` from anywhere and write their figures into `results/` of the checkout. To write them somewhere else, set the environment variable `PEC_APERTURE_RESULTS` to the target folder.

## Usage

Check the installation:

```bash
python tests/smoke_test.py
```

Solve one case and print the verification table:

```python
from pec_circular_aperture import aperture_coeffs as ac

p, alpha, (Qgrid, beta_p, beta_s) = ac.run_case(m=1, ell_max=8, k=2.0, beta_v=0.5)
```

Compute a physical quantity, the energy-loss probability at one frequency, summed over the azimuthal orders:

```python
from pec_circular_aperture import aperture_coeffs as ac

k, R, beta_v = 1.0, 0.6, 0.7      # frequency k = ωa/c, path radius R/a, speed v/c

# Loss probability per unit k at one frequency (paper Eq. 21 at R' = R):
# sum over m = -M..M, using Gamma_{-m} = Gamma_m.
terms = [ac.Gamma_m(m, k, R, beta_v, ell_max=16, ell_extrap=True) for m in range(8)]
Gamma = terms[0] + 2 * sum(terms[1:])
print(f"Gamma(R/a={R}, k={k}) = {Gamma:.4e}")
```

This prints `Gamma(R/a=0.6, k=1.0) = 2.3164e-03` in about 2 s, a point on the $`R/a = 0.6`$ curve of `results/loss_frequency.png`. Use `P_m` and `phi_m` the same way for the decoherence and the phase.

Regenerate a figure, for example the loss spectra:

```bash
python scripts/loss_spectra.py
```

Each script is split into `# %%` cells, so it can also be run cell by cell in VS Code or Spyder. The expensive mode-matching solves are kept separate from the cheap R and temperature stages.

## Figures

All figures are written to `results/`.

| File | Content | Script | Paper |
|---|---|---|---|
| `loss_frequency.png`, `loss_frequency_per_m.png` | loss probability $`\Gamma(R, R, \omega)`$, total and per $`m`$ | `loss_spectra.py` | Fig. 7(a) |
| `kandR.png` | frequency integrand of $`P`$ over $`(k, R/a)`$ | `decoherence_colormap.py` | Fig. 7(b) |
| `fig_aperture_decomap_m0…m3.png`, `fig_aperture_decomap_full.png` | $`P(R, 0)`$ vs $`a/\lambda_T`$ and $`R/a`$: contributions of single orders $`m`$, and total | `decoherence_map_aperture.py` | Figs. 7(c)–7(g) |
| `fig_aperture_decomap_m4.png` | the $`m = 4`$ contribution (convergence check) | `decoherence_map_aperture.py` | — |
| `fig_aperture_lens_asweep.png` | focal-plane intensity for increasing temperature | `lens_intensity_aperture.py` | Fig. S3 (Suppl.) |
| `fig_aperture_lens_decomposition.png` | intensity split into phase-only, decoherence-only and full effect | `lens_intensity_aperture.py` | Fig. S3 (Suppl.) |
| `convergence_ell.png` | error of $`\mathrm{Re}\{B_1\}`$ vs $`\ell_{\max}`$, plain and extrapolated | `convergence_ell.py` | — |

Run times on a 10-core laptop, with the four scripts running in parallel at 2 BLAS threads each and the default `ELL_EXTRAP = True`: `loss_spectra.py` 8 min, `decoherence_colormap.py` 35 min, `decoherence_map_aperture.py` 31 min, `lens_intensity_aperture.py` 56 min (`convergence_ell.py` takes a few seconds). With `ELL_EXTRAP = False` they take about half as long (loss about a quarter). Most of the time goes into the mode-matching solves and into evaluating $`J_m(QR)`$ on the dense $`(Q, R)`$ grids.

## Conventions

Lengths are in units of the hole radius $`a`$, with Gaussian units and time dependence $`e^{-i\omega t}`$. All arithmetic is complex128.

## Development methodology

The mathematical formulation is that of the paper above, and the numerical algorithms were designed by the author. The software implementation was substantially supported by AI-assisted coding tools, including help with debugging, refactoring, testing and documentation.

The author reviewed and validated the numerical implementation and the scientific results, and takes responsibility for the released software and its scientific content.

## Citing

If you use this code, please cite the paper above. GitHub's "Cite this repository" button gives the reference from [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
