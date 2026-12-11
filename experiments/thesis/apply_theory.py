# -*- coding: utf-8 -*-
"""Insert the derived risk criterion (Section 4.3), the comparison Section 5.9,
Table 10, the figure caption and the abstract / contributions rewording."""
import io
import os

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MANUSCRIPT_v0.md")
s = io.open(P, encoding="utf-8").read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)


ABSTRACT_OLD = r"""The reason is a mismatch between the estimator and the loss. Dividing by a
completion share adds an amount proportional to the visible count, whereas the
absolute loss that count maps are scored under is minimised by adding the
conditional median of the unreported mass, which is zero until the expected
unreported mass per unit-day exceeds about 0.7."""

ABSTRACT_NEW = r"""The reason is not that the completion share is poorly estimated but that
multiplying by its inverse is the wrong operation, for two distinct reasons.
First, it adds an amount proportional to a count whose noise is itself
proportional to that count, so the ratio of its error to the error of leaving
the data alone is monotone decreasing in the expected unreported mass per
unit-day, falling from 2 toward 0 and crossing 1 near 0.9 incidents. Second, even
an additive correction by the conditional mean is not the absolute-loss optimum,
which is the conditional median and is zero until zero stops being the more
likely outcome, at about 0.7 incidents. Both criteria are computed, not fitted,
and both are checked on 21 cells spanning two agencies, four lags and five
supports: the computed ratio orders the measured ratios in every cell (sign
agreement 21 of 21, correlation 0.97 on logs)."""

CONTRIB_OLD = r"""3. **Two boundaries, one diagnostic.** The expected unreported mass per unit-day
   separates the regimes, but two different thresholds live in it. A median
   correction begins to move where zero stops being the more likely outcome
   ($\ln 2$ for the Poisson case), whereas the division reverses sign at a
   quantity we can only bracket empirically, between 0.45 and 1.5 incidents per
   unit-day. A budget that treats these as one number will misplace the regime
   change."""

CONTRIB_NEW = r"""3. **Two boundaries, one diagnostic, both computable.** The expected unreported
   mass per unit-day separates the regimes, but two different thresholds live in
   it. A median correction begins to move where zero stops being the more likely
   outcome ($\ln 2$ for the Poisson case). The division reverses sign where the
   expected absolute error of a share-proportional increment crosses that of
   doing nothing, which is $\mu^{*} \approx 0.64/p$, about 0.93 at the completion
   shares here. The first threshold is a property of the unreported mass, the
   second of its joint law with the visible count, and on 21 cells the computed
   second threshold orders the measured ratios in every cell."""

BOUND_OLD = r"""which reduces to the sum above when $c$ is an integer, and the division's
increment is $c = V(1/p - 1)$. Two boundaries must therefore be kept apart. The
first is where the optimal integer increment leaves zero, $P(U = 0 \mid X) = 1/2$,
which is the $\ln 2$ boundary. The second is where the division turns from
harmful to helpful, that is, where the integral above changes sign; this depends
on $V$ as well as on the distribution of $U$, is not $\ln 2$ in general, and we
do not claim to derive it. Section 5.6 locates it only to within a bracket."""

BOUND_NEW = r"""which reduces to the sum above when $c$ is an integer, and the division's
increment is $c = V(1/p - 1)$. Two boundaries must therefore be kept apart. The
first is where the optimal integer increment leaves zero, $P(U = 0 \mid X) = 1/2$,
which is the $\ln 2$ boundary.

The second is where the division turns from harmful to helpful, and it can be
computed rather than bracketed. Because the increment depends on $V$, the loss
difference now averages over the joint law of $(V, U)$. Under independent
dilution the two are independent Poisson variates with means $p\lambda$ and
$(1-p)\lambda$, and the ratio of the division's expected absolute error to that
of the visible count,

$$\rho(\mu, p) = \frac{\mathbb{E}\bigl|(1-p)V/p - U\bigr|}{\mu},
\qquad \mu = (1-p)\lambda,$$

is monotone decreasing in $\mu$, with two clean limits. As $\mu \to 0$ a reported
incident almost never has an unreported companion, so the increment adds about as
much error as the deficit it removes, and $\rho \to 2$. As $\mu$ grows,
$(1-p)V/p - U$ keeps mean zero while its standard deviation grows like
$\sqrt{\mu}$, so $\rho \sim 0.8/\sqrt{p\mu} \to 0$ and the division wins by an
increasing margin. A ratio that starts at 2, decreases, and tends to 0 crosses one
exactly once, at $\mu^{*}(p) \approx 0.64/p$; at the completion shares of this
paper that is 0.93, not $\ln 2 = 0.69$.

Day-level overdispersion lowers the crossing. If the intensity of a unit-day
carries a multiplicative factor with mean one and variance $1/k$, the visible
count gains variance faster than the unreported mass does at small $\mu$, and the
crossing falls to about 0.63 at $k = 1$ and 0.54 at $k = 0.5$. These numbers are
computed from the model, not estimated from the data.

The reversal is therefore a variance effect and not evidence that the visible and
unreported counts are associated: at fine support the division multiplies a count
whose noise is comparable to its mean, and inflation dominates; at coarse support
the same multiplication adds an amount whose error is small relative to the
deficit it removes. The mean-versus-median distinction is a second and separate
effect, because even the additive mean $V + \mu$ is not the absolute-loss optimum
on unit-days where the median increment is still zero."""

LADDER_OLD = r"""It crosses zero between mu = 0.45 and mu = 1.53. That bracket contains the
boundary $\ln 2 = 0.69$ at which a median correction stops being zero, but the
two quantities are not the same: the data locate the division's reversal only to
within that bracket, while the criterion of Section 4.3 predicts where a median
begins to move."""

LADDER_NEW = r"""It crosses zero between mu = 0.45 and mu = 1.53, which brackets the derived
crossing of Section 4.3 (0.93 at these completion shares) and sits well above
$\ln 2 = 0.69$, the point at which a median correction stops being zero. The
proximity of the bracket to the derived value is not a fit: the ratio of Section
5.9 is computed from $\mu$, $p$ and one dispersion term, with nothing estimated
on the evaluation window."""

SECTION = r"""### 5.9 The derived ratio orders the measured ratios

Section 4.3 gives the expected absolute error of the division relative to the
visible count as a function of three quantities: the unreported mass per
unit-day, the completion share, and the strength of day-level overdispersion.
All three are estimated from mature history, so the ratio can be computed for a
support before its evaluation window is scored. Table 10 does this on the five
ladder supports, on both New York supports at two lags, and on the two Los
Angeles supports. The dispersion term is the one estimated for that support
($k = \mu/(\phi - 1)$ with $\phi$ from the residual mean square), so no free
parameter is tuned to the comparison.

| support | window | lag | $\mu$ | $p$ | $k$ | measured | computed |
|---|---|---|---|---|---|---|---|
| 250 m | 2023-12 | 0 | 0.037 | 0.693 | 0.31 | 1.89 | 1.73 |
| 500 m | 2023-12 | 0 | 0.130 | 0.693 | 0.92 | 1.59 | 1.57 |
| 1000 m | 2023-12 | 0 | 0.451 | 0.693 | 2.18 | 1.10 | 1.21 |
| 2000 m | 2023-12 | 0 | 1.528 | 0.693 | 4.40 | 0.68 | 0.75 |
| 4000 m | 2023-12 | 0 | 4.752 | 0.693 | 7.81 | 0.41 | 0.43 |
| grid | 2023-12 | 0 | 0.422 | 0.654 | 2.11 | 1.13 | 1.25 |
| grid | 2023-12 | 7 | 0.070 | 0.940 | 0.23 | 1.73 | 1.45 |
| precinct | 2023-12 | 0 | 5.120 | 0.689 | 11.64 | 0.48 | 0.42 |
| precinct | 2023-12 | 7 | 0.855 | 0.947 | 7.77 | 0.89 | 0.88 |
| LA station | 2026 | 0 | 1.489 | 0.770 | 17.71 | 0.54 | 0.74 |
| LA grid | 2026 | 0 | 0.023 | 0.770 | 0.22 | 1.74 | 1.77 |

*Table 10. Measured and computed absolute-error ratio of the division. Measured
is MAE(division)/MAE(visible counts); computed is $\rho(\mu, p, k)$ of Section
4.3. Rows are a subset of the 21 cells used for the agreement statistics below.*

Across all 21 cells the two columns agree in sign in every case: the division is
computed to help exactly where it is measured to help, including the two Los
Angeles supports and the four lags. On logs the correlation is 0.966
($p < 10^{-11}$), the rank correlation 0.948, and the mean absolute deviation is
0.11. The two worst misses are at 250 m (1.73 computed against 1.89 measured) and
at the Los Angeles stations (0.74 against 0.54). Both run the same way: the
measured ratio sits further from one than the computed one, so the independent
model understates how strongly the division behaves at the extremes.

The computed ratio also settles a question the ladder leaves open. The ladder
alone locates a sign change between 0.45 and 1.53 incidents per unit-day, which
leaves open whether the mechanism is the support, the count, or the city. The
ratio is a function of $\mu$ and $p$ only, and it predicts the Los Angeles cells
at $\mu$ values the ladder does not cover, with no refitting.

A conditional version of the model does not improve on this. Replacing the
marginal unreported mass by the Gamma-Poisson posterior mean
$(1-p)(a+V)/(b+p)$, which uses the visible count of the day being corrected,
raises lag-0 error at both supports: 2.49 against 1.95 at precincts and 0.54
against 0.35 at the grid, with the unit-scaled variant at 2.53 and 0.52. The same
holds for the conditional median (2.41 and 0.42). Once a unit's mature rate is
known, the count of that particular day adds no usable information about the mass
missing from it, which is what a variance-driven inequality predicts.

"""

CAPTION_NEW = r"""**Figure 4. The computed risk of the division and the measured ratios.** (A)
$\rho(\mu, p)$ of Section 4.3 at $p = 0.69$ for independent dilution and for two
strengths of day-level overdispersion, with the five ladder supports placed at
their own $\mu$ and measured ratio. The dashed vertical line is $\ln 2$, the
boundary of the median correction; the boundary of the division is where each
curve crosses 1. (B) Measured against computed ratio for all 21 cells, log axes,
with the identity line.

**Figure 3. One loss, five supports.**"""


def main():
    rep(ABSTRACT_OLD, ABSTRACT_NEW)
    global s
    i = s.index("3. **Two boundaries")
    j = s.index("4. **A budget", i)
    s = s[:i] + CONTRIB_NEW + "\n" + s[j:]
    rep(BOUND_OLD, BOUND_NEW)
    rep(LADDER_OLD, LADDER_NEW)
    rep("## 6. Discussion", SECTION + "## 6. Discussion")
    rep("**Figure 3. One loss, five supports.**", CAPTION_NEW)
    io.open(P, "w", encoding="utf-8", newline="\n").write(s)
    print("written, words", len(s.split()))


if __name__ == "__main__":
    main()
