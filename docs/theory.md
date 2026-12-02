# Quantities computed by the code

This code implements Sec. IV and Appendix D of

> C. I. Velasco and F. J. García de Abajo, "Electron decoherence in cylindrical holes and circular apertures", [Phys. Rev. B **114**, 225402 (2026)](https://doi.org/10.1103/dxbg-9bs6).

This page restates the paper's formulas in the dimensionless variables that the code uses. Equation numbers are the paper's. Comments in the code cite them as "paper Eq. (N)".

## Setup and units

A fast electron moves along $`z`$ with velocity $`v`$, parallel to the axis of a circular hole of radius $`a`$ in a thin perfect-electric-conductor film. Each electron path is a straight line at transverse position $`(R, \varphi)`$. The decoherence probability compares two paths, $`(R, \varphi)`$ and $`(R', \varphi')`$.

The paper uses dimensional Gaussian units. The code sets $`a = c = \hbar = 1`$, so:

- lengths, including $`R`$ and $`R'`$, are in units of $`a`$;
- $`k = \omega a/c`$ is the frequency, and $`\int d\omega/\omega = \int dk/k`$;
- $`\beta = v/c`$, $`\gamma = 1/\sqrt{1 - \beta^2}`$, and the electron's evanescent field decays as $`I_m(\mu R)`$ with $`\mu = k/(\beta\gamma) = \omega a/(v\gamma)`$;
- $`e^2/\hbar c = \alpha`$, so the paper's prefactor $`e^2 c/(\pi\hbar\omega v^2\gamma)`$ becomes $`\alpha/(\pi k\beta^2\gamma)`$;
- $`\lambda_T = 2\pi\hbar c/(k_B T)`$ is the thermal wavelength, so $`\coth[\hbar\omega/(2k_B T)] = \coth[k/(4\pi a/\lambda_T)]`$;
- $`m`$ is the signed azimuthal order. $`I_m`$ and $`J_m`$ are the modified and ordinary Bessel functions.

## Mode matching (Appendix D)

For each $`m`$ and $`k`$, the field inside the hole is expanded in standing waves with coefficients $`\alpha^\sigma_{m\ell}`$, where $`\sigma \in \{p, s\}`$ and $`\ell = 1, \dots, \ell_{\max}`$. The field outside the hole is a continuum of radial waves with coefficients $`\beta^\sigma_{mQ}`$. Matching the tangential fields over the hole gives a linear system $`A \cdot \alpha = b`$, and $`\beta^\sigma_{mQ}`$ follows from $`\alpha`$.

The code works with the reduced amplitudes $`\tilde\beta^\sigma_{mQ}`$. These are independent of the electron path, because the source factor $`(ie/v\gamma)\, e^{-im\varphi'} I_m(\mu R')`$ is set to 1. The path dependence returns through the factors $`I_m(\mu R)`$ and $`e^{\pm im\varphi}`$ in the observables below. The observables depend on the outgoing p-polarized (TM) field only through

```math
B_m(R, k) = \int_0^\infty dQ \, \frac{Q^2}{Q^2 + \mu^2} \, J_m(QR) \, \tilde\beta^p_{mQ}(k) . \tag{20}
```

`B_coeff` evaluates Eq. (20). `_B_integral` evaluates it on a precomputed quadrature grid. Under $`m \to -m`$, $`B_{-m} = B_m`$.

## Energy-loss probability

Eq. (21) gives the generalized loss probability $`\Gamma(R, R', \omega)`$. The code uses the single-path case $`R' = R`$, which is the EELS probability at $`T = 0`$. Per unit $`k`$:

```math
\Gamma(R, k) = \sum_{m=-\infty}^{\infty} \Gamma_m(R, k) , \qquad
\Gamma_m(R, k) = \frac{2\alpha}{\pi k \beta^2 \gamma} \, I_m(\mu R) \, \mathrm{Re}\{B_m(R)\} . \tag{21}
```

`Gamma_m` returns $`\Gamma_m`$. There is no thermal factor. $`\Gamma`$ diverges as $`1/k`$ for $`k \to 0`$. `scripts/loss_spectra.py` plots $`\Gamma`$, as in Fig. 7(a).

## Decoherence probability

```math
P(R, R') = \int_0^\infty dk \sum_{m=-\infty}^{\infty} P_m(R, R', k) , \tag{22}
```

```math
\begin{aligned}
P_m(R, R', k) = {} & \frac{\alpha}{\pi k \beta^2 \gamma} \coth\!\left[\frac{k}{4\pi a/\lambda_T}\right] \mathrm{Re}\Big\{ I_m(\mu R) \, B_m(R) + I_m(\mu R') \, B_m(R') \\
& - e^{i m (\varphi - \varphi')} I_m(\mu R') \, B_m(R) - e^{-i m (\varphi - \varphi')} I_m(\mu R) \, B_m(R') \Big\} .
\end{aligned}
```

`P_m` returns $`P_m`$ for one signed order $`m`$. When $`R' = 0`$, $`I_m(0) = B_m(0) = 0`$ for $`m \neq 0`$, so only $`m = 0`$ keeps the $`R'`$ terms. The scripts use this reduced form:
- `scripts/decoherence_colormap.py` gives the spectral density, Fig. 7(b);
- `scripts/decoherence_map_aperture.py` gives the integrated $`P(R, 0)`$ per order and summed over $`m`$, Figs. 7(c)–7(g).

## Elastic phase (Appendix D4)

```math
\chi(R, R') = \int_0^\infty dk \, \big[\Phi(R', k) - \Phi(R, k)\big] , \qquad
\Phi(R, k) = \frac{\alpha}{\pi k \beta^2 \gamma} \sum_{m=-\infty}^{\infty} I_m(\mu R) \, \mathrm{Im}\{B_m(R)\} .
```

`phi_m` returns the term of order $`m`$ in $`\Phi`$. The phase has no thermal factor, so once integrated over $`k`$ it depends only on $`R/a`$, $`R'/a`$ and $`v`$, not on the hole radius or the temperature.

## Electron-lens intensity

A lens with numerical aperture NA and focal length $`f`$ sits after the hole. The lens radius is set equal to $`a`$. It images the exit wave onto an analyzer plane. Up to a constant prefactor, the intensity at analyzer position $`x`$ is

```math
\begin{aligned}
I(x) \propto {} & \int_0^{2\pi} d\varphi \int_0^{\mathrm{NA}} \theta \, d\theta \int_0^{\mathrm{NA}} \theta' \, d\theta' \, \exp\!\big[-P(\theta f, \theta' f, \varphi) + i \chi(\theta f, \theta' f)\big] \\
& \times J_0\!\left[2\pi \frac{x}{\lambda_e} \sqrt{\theta^2 + \theta'^2 - 2\theta\theta' \cos\varphi}\right] ,
\end{aligned} \tag{24}
```

where $`\lambda_e`$ is the electron wavelength. $`\chi`$ changes sign when $`\theta`$ and $`\theta'`$ are swapped, so over the symmetric integration domain $`e^{i\chi}`$ can be replaced by $`\cos\chi`$. `scripts/lens_intensity_aperture.py` evaluates Eq. (24), normalized to unit area. This is the aperture result shown in Fig. S3 of the paper's Supplemental Material.

## Numerical convergence

See [convergence.md](convergence.md) for the $`\ell_{\max}`$ and $`Q_{\max}`$ truncations.
