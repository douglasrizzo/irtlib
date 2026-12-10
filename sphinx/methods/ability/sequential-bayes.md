# Sequential Bayesian Estimate

:API: {py:func}`irtlib.ability.sequential_bayes`
:Sources: {cite:t}`Jensema1977`; {cite:t}`McBride1977`; {cite:t}`vanderLinden1998`

## Motivation

Owen's sequential Bayesian procedure carries only two numbers from one response to the next: a
mean and a variance. At each step the prior is a normal distribution {cite:p}`McBride1977{p. 122}`,
and the response turns it into a posterior, which is replaced by the normal distribution with the
same mean and variance, the prior of the next step {cite:p}`vanderLinden1998{p. 203}`. {doc}`eap`,
by contrast, computes the posterior of all the responses at once. {cite:t}`vanderLinden1998{p. 203}`
reports that Owen motivated the approximation by showing that, under his item selection rule, for
mild bounds on its tolerance, the mean goes to the true ability in mean square as the number of
items grows.

The estimate depends on the order of the responses, and it differs from EAP's estimate of the same
responses under the same prior. It replicates the adaptive-testing studies that used the procedure,
and shows how far the normal approximation moves from the full posterior. It is the one estimator of
{mod}`irtlib.ability` that reads the order of the columns.

## Definition

Write the approximation after $n$ responses as the normal distribution $N(\mu_n, \sigma_n^2)$, with
mean $\mu_n$ and standard deviation $\sigma_n$. It starts from the prior, $N(\mu_0, \sigma_0^2)$;
{cite:t}`Jensema1977{p. 113}` starts from $N(0, 1)$, the ability distribution assumed for the
population. Examinee $j$'s next response, $u_{ij}$ to item $i$, updates the approximation by Bayes'
theorem {cite:p}`Jensema1977{pp. 111–112, Equations 3 and 10}`:

$$
p(\theta \mid u_{ij})
\propto
\phi\left(\frac{\theta - \mu_n}{\sigma_n}\right)
P_i(\theta)^{u_{ij}}\, Q_i(\theta)^{1 - u_{ij}},
$$

where $\phi$ is the standard normal density. The approximation after the update is the normal
distribution with the same mean and variance {cite:p}`vanderLinden1998{p. 203}`:

$$
\mu_{n+1} = \mathrm{E}[\theta \mid u_{ij}],
\qquad
\sigma_{n+1}^2 = \mathrm{Var}[\theta \mid u_{ij}].
$$

The responses enter in the order they were given. The estimate after $n$ responses is
$\hat{\theta} = \mu_n$, and its standard error is $\sigma_n$ {cite:p}`Jensema1977{p. 113}`. A correct
response moves the mean up and an incorrect one moves it down, as {cite:t}`vanderLinden1998{p. 215}`
notes of Owen's closed forms.

Owen's procedure assumes normal-ogive item characteristic curves with a guessing parameter
{cite:p}`Jensema1977{p. 111, Equations 1 and 2}`, under which both moments have closed forms
{cite:p}`Jensema1977{pp. 111–112, Equations 5 to 18}`; {cite:t}`vanderLinden1998{pp. 214–215, Equations
A1 to A6}` also writes them out. irtlib keeps Owen's update but not his model: $P_i(\theta)$ is the
four-parameter logistic of {doc}`/methods/models/item-response-functions`, whose moments have no
closed form, so irtlib computes them numerically. Jensema selects the next item by its smallest
expected posterior variance {cite:p}`Jensema1977{pp. 112–113, Equations 19 to 22}`;
{cite:t}`vanderLinden1998{p. 203}` describes Owen's own rule as an item whose difficulty lies within
a small distance of the current mean, and the smallest expected posterior variance as an alternative
Owen mentioned. irtlib leaves the choice of items to the caller.

## Implementation

**The update.** Each update is the {doc}`eap` estimate of the one response under the prior
$N(\mu_n, \sigma_n^2)$, on equally spaced nodes: the mean and standard deviation of the prior
density times the likelihood, summed over the nodes. The log-likelihood's slope lies between 0 and
$a_i$, so the response moves the mean by at most $a_i\sigma_n^2$, and not much past $b_i$, where the
likelihood levels off.

**The first grid.** It has `n_nodes` nodes. With $h$ for `half_width`, it runs $h\sigma_n$ either
side of $\mu_n$. On the response's side (above after a correct response), it runs further by
$\min(a_i\sigma_n^2, \delta + \sigma_n)$, where $\delta \ge 0$ is how far $b_i$ lies beyond $\mu_n$
on that side.

**Recentring.** A grid is accepted when it holds the update's mean $\pm h$ of its standard
deviations, and past them as far as the update's tails need, to within half a node spacing, and its
nodes are at most 1.5 times as far apart as `n_nodes` nodes over the update's mean $\pm h$ standard
deviations. Otherwise the update is computed again on a grid that reaches that far, or half the last
grid's width if that is wider. It has `n_nodes` nodes, and as many more as cover the tails at the
spacing of `n_nodes` nodes over the update's mean $\pm h$ standard deviations, or at half the last
grid's spacing if that is wider: a grid too coarse for the update gives it a standard deviation no
finer than its spacing. At most 30 grids are used; an update that none of them holds keeps the
moments of the last, unchecked. With 5 nodes over $\pm 8$ standard deviations, 4 standard
deviations apart, an incorrect answer to an item of $a_i = 6.67$, $b_i = -3.52$, $c_i = 0.2$ and
$d_i = 0.95$ from $N(0.87, 0.70^2)$ ends that way, with a standard deviation of 0.073 where the
update's is 0.70; Accuracy, below, gives the spacings that resolve an update.

**The tails.** A grid reaches far enough when the mass of the update past each end is at most
$10^{-6}$ of its whole mass, the mass the grid's sum gives. irtlib bounds the mass past an end in
closed form. The likelihood of a correct response rises from $c_i$ to $d_i$, so below an ability it is
at most its value there, and above it at most $d_i$. It is also at most
$c_i + (d_i - c_i) e^{a_i(\theta - b_i)}$, whose integral against the normal density is $c_i$ times a
normal tail plus $(d_i - c_i)$ times a scaled tail of the normal moved up by $a_i\sigma_n^2$. An
incorrect response's likelihood is a correct one's mirrored, with $b_i$, $c_i$ and $d_i$ taken to
$-b_i$, $1 - d_i$ and $1 - c_i$. A
normal distribution leaves $2.9 \times 10^{-7}$ of its mass past 5 standard deviations on one side, so
an update close to normal needs no more than its mean $\pm 5$ standard deviations. The tails matter
where the update is far from normal. A guessing parameter leaves the share
$c_i\phi((\theta - \mu_n)/\sigma_n)$ near $\mu_n$ after a correct response, however hard the item is.
A correct response to an item at $b_i = 1.8$ with $a_i = 3.5$, $c_i = 0.002$ and $d_i = 0.95$, from
$N(0, 1)$, puts 3.7% of the update there. A grid of the update's mean $\pm 5$ standard deviations cuts
it off below $-1.83$, and misses the update's moments by $9.5 \times 10^{-3}$ with 21 nodes and
$1.3 \times 10^{-2}$ with 161; a grid that reaches as far as the tails need misses them by
$1.5 \times 10^{-5}$ and $3.1 \times 10^{-5}$ (measured 2026-12-08).

**Accuracy.** Against SciPy's adaptive integration of the prior density times the likelihood, the
largest errors of an update's mean and standard deviation, as fractions of $\sigma_n$, were, with
$h = 5$ (measured 2026-12-08, 2,500 random updates in each row, priors with $\sigma_n$ from 0.01 to
3, either response):

| Items | 21 nodes | 41 nodes | 81 nodes | 161 nodes |
|---|---|---|---|---|
| $a_i\sigma_n \le 4$, $\lvert b_i - \mu_n \rvert \le 3\sigma_n$, $d_i$ of 0.95 or 1, $c_i$ of 0 or from 0.05 to 0.25 | $1.06 \times 10^{-3}$ | $1.52 \times 10^{-5}$ | $1.84 \times 10^{-5}$ | $2.03 \times 10^{-5}$ |
| the same, $c_i$ from 0 to 0.05 | $2.38 \times 10^{-3}$ | $2.63 \times 10^{-5}$ | $3.09 \times 10^{-5}$ | $3.35 \times 10^{-5}$ |
| $a_i\sigma_n$ from 4 to 8, $b_i$ from 5 to $40\sigma_n$ away, the response against the odds, $c_i = 0$, $d_i = 1$ | $2.62 \times 10^{-3}$ | $1.48 \times 10^{-5}$ | $1.73 \times 10^{-5}$ | $1.86 \times 10^{-5}$ |
| $a_i\sigma_n$ from 4 to 8, $\lvert b_i - \mu_n \rvert \le 3\sigma_n$, $c_i$ to 0.25, $d_i$ from 0.9 | $7.34 \times 10^{-2}$ | $3.38 \times 10^{-3}$ | $4.96 \times 10^{-5}$ | $5.30 \times 10^{-5}$ |
| $a_i\sigma_n$ from 8 to 32, the same | $0.451$ | $0.129$ | $1.75 \times 10^{-2}$ | $1.24 \times 10^{-3}$ |

The settings matter through the spacing of the nodes over the update's mean $\pm h$ standard
deviations, whatever $h$: on 150 updates of the first row's items, spacings of 0.25, 0.5 (the
defaults'), 1 and 2.5 standard deviations gave errors up to $1.8 \times 10^{-5}$,
$4.6 \times 10^{-4}$, $4.0 \times 10^{-2}$ and $0.60$ (measured 2026-12-08). The nodes are spaced
by the update's spread, not by the item's curve, so an item whose curve rises over much less than
the update's standard deviation, a discrimination above about $4/\sigma_n$, needs more nodes. A
nearly vertical curve, $a_i = 1000$, is a step: from $N(0, 1)$, with $b_i$ from $-3$ to 3, 21 nodes
miss the update by up to $0.09$ when $c_i = 0$ and $d_i = 1$, and by up to $0.27$ after an incorrect
response when $d_i = 0.95$; 401 nodes miss it by up to $0.004$ and $0.011$. Where the nodes resolve the update,
the errors stop falling near $2$ to $5 \times 10^{-5}$: they come from the share of the update the
grid leaves past its ends, and fall below $10^{-8}$ in the first four rows with 161 nodes when that
share is $10^{-10}$ in place of $10^{-6}$.

**Rows.**

- The answered items are taken in column order; a missing response, NaN, is skipped.
- A row with no response has the prior's mean and standard deviation.
- The evaluation count adds up the nodes of every grid of every update.
- The standard deviation the approximation carries, and the standard error, is never below
  $10^{-5}$, so that a grid a few such standard deviations wide still has width at the extremes of
  the ability scale.
- The estimate is the last mean as it is: hard, discriminating items can carry it past $\pm 6$, and
  no range enters the result ({doc}`ADR-0010 </adr/0010-ability-estimation-contract>`).

## Parameters

```{list-table}
:header-rows: 1
:widths: 18 14 42 26

* - Parameter
  - Default
  - Description
  - Default from
* - `prior_mean`
  - `0.0`
  - Mean of the normal prior, $\mu_0$; finite.
  - {cite:t}`Jensema1977{p. 113}`
* - `prior_sd`
  - `1.0`
  - Standard deviation of the normal prior, $\sigma_0$; finite and at least $10^{-5}$.
  - {cite:t}`Jensema1977{p. 113}`
* - `n_nodes`
  - `21`
  - Number of nodes of a grid over the update's mean $\pm h$ standard deviations, both ends
    included; at least 5.
  - catsim's `OwenEstimator`, with the accuracy above
* - `half_width`
  - `5.0`
  - How many standard deviations, $h$, a grid reaches at least either side of the update's mean;
    finite and at least 1.
  - catsim's `OwenEstimator`, with the accuracy above
```

## Guarantees

1. A row with no response has the prior's mean as its estimate and the prior's standard deviation as
   its standard error.
2. After each answered column, in column order, the estimate is the mean of one update of the
   approximation from the answered columns before it, and its standard error is that update's
   standard deviation, at least $10^{-5}$.
3. The same responses in the same column order always give the same estimate, and a row gives the
   same estimate alone as in any matrix. Another order of the columns can give another.
4. The estimate is finite for any responses, all correct and all incorrect included, and its
   standard error is finite and positive.

## References

```{bibliography}
:filter: docname in docnames
```

## API Reference

```{eval-rst}
.. autofunction:: irtlib.ability.sequential_bayes
```
