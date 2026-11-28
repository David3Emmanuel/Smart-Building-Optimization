#!/usr/bin/env python3
"""Fit a quarterly Markov transition matrix to a published Weibull service life.

Construction (Section 3.3.4):
  1. K-1 state boundaries at equal intervals of the Weibull CDF, b_j = F^-1(j/K).
  2. Each state's exit probability is its average hazard over that age band,
     p_k = 1 - exp(-lambda_k * dt) with lambda_k = -ln[S(b_k)/S(b_k-1)]/(b_k-b_k-1).
  3. All exit probabilities are scaled by one factor so the chain's mean time to
     failure equals the published life.

Step 3 is a calibration, not a consequence of the boundaries: geometric dwell
times cannot follow a wear-out hazard, so the chain's failure CDF deviates from
the Weibull's. The worst deviation is printed with every run.

    python weibull_tpm.py --life 30 --beta 3 --latex

Needs numpy and scipy.
"""

import argparse

import numpy as np
from scipy.stats import weibull_min


def build(life, beta, states, dt, life_as="mean"):
    """Return (rv, edges, exit probabilities, matrix)."""
    unit = weibull_min(c=beta, scale=1.0)
    if life_as == "mean":
        scale = life / unit.mean()
    elif life_as == "median":
        scale = life / unit.median()
    else:
        scale = life
    rv = weibull_min(c=beta, scale=scale)

    edges = np.r_[0.0, rv.ppf(np.arange(1, states) / states)]
    lam = -np.diff(rv.logsf(edges)) / np.diff(edges)   # average hazard per band
    p = -np.expm1(-lam * dt)
    p *= dt * np.sum(1.0 / p) / life                   # calibrate to the mean

    matrix = np.zeros((states, states))
    i = np.arange(states - 1)
    matrix[i, i] = 1.0 - p
    matrix[i, i + 1] = p
    matrix[-1, -1] = 1.0
    return rv, edges, p, matrix


def cdf_error(p, dt, rv, life):
    """Largest gap between the chain's failure CDF and the Weibull's."""
    n = int(2.5 * life / dt)
    mass = np.r_[1.0, np.zeros(len(p))]
    cdf = np.empty(n)
    for t in range(n):
        nxt = np.zeros_like(mass)
        nxt[:-1] += mass[:-1] * (1.0 - p)
        nxt[1:] += mass[:-1] * p
        nxt[-1] += mass[-1]
        mass = nxt
        cdf[t] = mass[-1]
    return float(np.max(np.abs(cdf - rv.cdf(np.arange(1, n + 1) * dt))))


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--life", type=float, default=30.0, help="published service life (years)")
    ap.add_argument("--life-as", choices=("mean", "median", "characteristic"),
                    default="mean", help="which parameter the published life names")
    ap.add_argument("--beta", type=float, default=3.0, help="Weibull shape")
    ap.add_argument("--states", type=int, default=4, help="condition states")
    ap.add_argument("--period-years", type=float, default=0.25, help="length of one period")
    ap.add_argument("--latex", action="store_true", help="also print a LaTeX pmatrix")
    args = ap.parse_args()

    rv, edges, p, P = build(args.life, args.beta, args.states,
                            args.period_years, args.life_as)
    mean_life = args.period_years * float(np.sum(1.0 / p))

    print(f"beta {args.beta:g}  scale {rv.kwds['scale']:.3f} y"
          f"  mean {rv.mean():.2f} y  states {args.states}"
          f"  period {args.period_years:g} y")
    print()
    for k in range(args.states - 1):
        print(f"  state {k + 1}: {edges[k]:6.2f} - {edges[k + 1]:6.2f} y"
              f"   p {p[k]:.4f}   mean dwell {args.period_years / p[k]:5.2f} y")
    print()
    width = 9
    print("        " + "".join(f"{'to ' + str(j + 1):>{width}}" for j in range(args.states)))
    for i, row in enumerate(P):
        print(f"from {i + 1}  " + "".join(f"{v:>{width}.4f}" for v in row))
    print()
    print(f"  mean life {mean_life:.2f} y vs published {args.life:g}"
          f"   worst CDF error {cdf_error(p, args.period_years, rv, args.life):.3f}")

    if args.latex:
        body = " \\\\\n".join(" & ".join(f"{v:.4f}" for v in row) for row in P)
        print("\n\\begin{equation}\nP = \\begin{pmatrix}\n"
              f"{body}\n\\end{{pmatrix}}\n\\end{{equation}}")


if __name__ == "__main__":
    main()
