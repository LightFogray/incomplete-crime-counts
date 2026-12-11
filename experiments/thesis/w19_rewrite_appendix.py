"""Replace Appendix A of the manuscript with the size-biased proof.

The Gil-Pelaez route in the previous version dropped the imaginary part of
phi_Z (which is non-zero), so its integrand was not the real part of phi_N.
The size-biased route avoids characteristic functions entirely and covers the
Gamma mixture without extra work. Verified by w17_coscheck.py (cosine term
matters for the integral) and w18_root.py (identity exact, roots vs k).
"""
import os

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MANUSCRIPT_v0.md")

NEW = r"""*Proof.* Let $Z$ take the value $(1-p)/p$ with probability $p$ and $-1$ with
probability $1-p$, so $\mathbb{E}Z = 0$ and $\operatorname{Var}Z = (1-p)/p$.
Given $N = V + U$ and $\theta$ the split of $N$ is binomial with success
probability $p$, hence

$$\frac{1-p}{p}V - U \;\overset{d}{=}\; \sum_{i=1}^{N} Z_i \equiv S_N ,$$

with the $Z_i$ independent of each other and of $N$, and $N \mid \theta \sim
\mathrm{Poisson}(\lambda\theta)$. Write $a_n = \mathbb{E}|S_n|/n$ for $n \geq 1$.
Since $\mathbb{E}[|S_N| \mid N] = N a_N$, the residual mean is
$\mathbb{E}|D| = \mathbb{E}[N a_N]$.

**Step 1 (size-biased Poisson).** For $N \sim \mathrm{Poisson}(m)$ and any $f$
with $\mathbb{E}|N f(N)| < \infty$,

$$\mathbb{E}[N f(N)] = \sum_{n \geq 1} n f(n)\frac{m^n e^{-m}}{n!}
= m\sum_{k \geq 0} f(k+1)\frac{m^k e^{-m}}{k!} = m\,\mathbb{E}[f(N+1)].$$

**Step 2 (average over the factor).** Conditioning on $\theta$ and applying
Step 1 with $m = \lambda\theta$ and $f = a$,

$$\mathbb{E}[N a_N \mid \theta] = \lambda\theta\,\mathbb{E}[a_{N+1} \mid \theta].$$

Let $\theta^{*}$ be the size-biased version of $\theta$, defined by
$\mathrm{d}F_{\theta^{*}}(x) = x\,\mathrm{d}F_{\theta}(x)$; this is a probability
law because $\mathbb{E}\theta = 1$. Averaging the display above and dividing by
$\mu = (1-p)\lambda$,

$$\rho(\mu, p, k) = \frac{1}{1-p}\,
\mathbb{E}_{\theta^{*}}\,\mathbb{E}_{N \sim \mathrm{Poisson}(\lambda\theta^{*})}
\bigl[a_{N+1}\bigr]. \tag{A1}$$

**Step 3 ($a_n$ is decreasing).** Take $n+1$ independent copies of $Z$ and let
$J$ be uniform on $\{1, \ldots, n+1\}$, with $\bar Z_{-J}$ the mean of the $n$
variables that remain. For fixed $Z_1, \ldots, Z_{n+1}$,

$$\mathbb{E}_J\bigl[\bar Z_{-J}\bigr]
= \frac{1}{n+1}\sum_{j=1}^{n+1}\frac{S_{n+1} - Z_j}{n}
= \frac{S_{n+1}}{n} = \bar Z_{n+1} ,$$

so $\bar Z_{n+1}$ is a conditional mean of $\bar Z_{-J}$, and Jensen's inequality
for $|\cdot|$ gives $|\bar Z_{n+1}| \leq \mathbb{E}_J|\bar Z_{-J}|$. Taking
expectations, $\mathbb{E}|\bar Z_{n+1}| \leq \frac{1}{n+1}\sum_j
\mathbb{E}|\bar Z_{-J}| = a_n$, that is $a_{n+1} \leq a_n$. The inequality is
strict because $|\cdot|$ is strictly convex and $Z$ is non-degenerate; the
implementation checks $a_{n+1} < a_n$ for every $n \leq 10^{4}$.

**Step 4 (decreasing in $\mu$).** If $\lambda_2 > \lambda_1$ then
$\mathrm{Poisson}(\lambda_2\theta^{*})$ stochastically dominates
$\mathrm{Poisson}(\lambda_1\theta^{*})$ for every $\theta^{*}$. Since $a_{n+1}$ is
strictly decreasing and the Poisson law puts mass on every $n$, the expectation
in (A1) is strictly smaller at $\lambda_2$. Hence $\rho$ is strictly decreasing
in $\lambda$, and $\mu = (1-p)\lambda$ moves with $\lambda$.

**Step 5 (the two limits).** As $\lambda \to 0$ the count $N$ tends to zero in
probability, so $\rho \to a_1/(1-p) = \mathbb{E}|Z|/(1-p) = 2$, using
$\mathbb{E}|Z| = p\,(1-p)/p + (1-p) = 2(1-p)$.

As $\lambda \to \infty$, the local limit theorem gives
$\mathbb{E}|S_n| \sim \sigma_Z\sqrt{2n/\pi}$ with $\sigma_Z^{2} = (1-p)/p$, so
$a_n \sim \sigma_Z\sqrt{2/(\pi n)}$. Substituting into (A1) and using
$1/\sqrt{N+1} \approx (\lambda\theta^{*})^{-1/2}$,

$$\rho \sim \frac{1}{1-p}\sqrt{\frac{1-p}{p}}\sqrt{\frac{2}{\pi}}\,
\frac{\mathbb{E}_{\theta^{*}}\bigl[\theta^{*-1/2}\bigr]}{\sqrt{\lambda}}
= \sqrt{\frac{2}{\pi p \mu}}\;\mathbb{E}_{\theta^{*}}\bigl[\theta^{*-1/2}\bigr].$$

For $\theta \equiv 1$ this is $\sqrt{2/(\pi p \mu)} \to 0$. For
$\theta \sim \mathrm{Gamma}(k,k)$ the size-biased law is
$\mathrm{Gamma}(k+1,k)$, and

$$\mathbb{E}\bigl[\theta^{*-1/2}\bigr]
= \frac{\sqrt{k}\;\Gamma(k+1/2)}{\Gamma(k+1)}
= \frac{\Gamma(k+1/2)}{\sqrt{k}\,\Gamma(k)} = \mathbb{E}\bigl[\sqrt{\theta}\bigr],$$

which is the coefficient stated in the proposition.

**Step 6 (unique root).** $\rho$ is continuous and strictly decreasing in $\mu$,
with limits $2$ and $0$, so it crosses the level one exactly once. $\square$

**Corollary.** $\mu^{*}(p,k)$ is continuous in $p$ and increasing in $k$: heavier
overdispersion lowers the whole curve and moves the root down. At $p = 0.693$ the
computed roots are $0.440$ ($k = 0.5$), $0.599$ ($k = 1$), $0.724$ ($k = 2$),
$0.818$ ($k = 5$) and $\mu^{*}(p,\infty) = 0.886$; `data/root_k.csv` records them.
The root is solved by `w10b_root.py` and `w18_root.py` from the double sum of
(A1), and `w16_proof.py` checks (A1) against the direct sum, the monotonicity, both
limits and the $\mathbb{E}[\sqrt{\theta}]$ coefficient (`data/proof_check.csv`).

*Remark on the characteristic-function route.* The identity (A1) is the one used
in the proof. The equivalent Gil-Pelaez form is used only for numerical
cross-checks, and there the imaginary part cannot be dropped:
$\varphi_Z(t) = p e^{i(1-p)t/p} + (1-p)e^{-it}$ is complex, so with
$h = 1 - \operatorname{Re}\varphi_Z$ and $g = \operatorname{Im}\varphi_Z$,

$$\operatorname{Re}\varphi_N(t) = \mathbb{E}_\theta\bigl[e^{-\lambda\theta h(t)}
\cos(\lambda\theta g(t))\bigr].$$

Discarding $\cos(\lambda\theta g)$ would change the value at the root from $1.000$
to $0.974$ (`w17_coscheck.py`, `data/coscheck.csv`). The $\mathrm{Gamma}(k,k)$
parameterisation is shape and rate, so $\mathbb{E}\theta = 1$; writing
$\mathrm{Gamma}(k, k/\lambda)$ instead would make the intensity $\lambda$ enter
twice, through the factor and through its mean.
"""


def main():
    with open(PATH, encoding="utf-8") as f:
        text = f.read()
    end = text.index("\n---\n\n## Figure captions")
    start = text.rindex("*Proof.* Let", 0, end)
    old = text[start:end]
    assert "Gil-Pelaez representation gives" in old, "unexpected appendix body"
    text = text[:start] + NEW.rstrip("\n") + text[end:]
    with open(PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print("replaced %d chars with %d chars" % (len(old), len(NEW)))


if __name__ == "__main__":
    main()
