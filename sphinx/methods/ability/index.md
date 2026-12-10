# Ability Estimation

```{py:module} irtlib.ability
```

Ability estimation gives each examinee's ability, with its standard error, from its responses to
items of known parameters. Each estimator is a function that takes a response matrix with one row
per examinee and one column per item, holding 1, 0 or NaN where the examinee did not answer the item,
and the items, one row `[a, b, c, d]` per column, with its settings as keyword arguments
({doc}`ADR-0010 </adr/0010-ability-estimation-contract>`). It returns an
{class}`~irtlib.ability.AbilityEstimates`: for each examinee an estimate, its standard error, the
number of evaluations of the estimator's objective or of its derivatives, and its warnings. A
warning about one examinee comes from the caller's line and names the examinee's row when the matrix
has more than one; the result keeps it without the row
({doc}`ADR-0016 </adr/0016-estimator-warnings>`). The
{doc}`number-correct-eap` takes the items alone and returns one estimate per number correct, which
every examinee who answered every item reads by its number correct.

The {doc}`sequential-bayes` is the one estimator whose estimate depends on the order of the columns:
it takes each examinee's answered items in column order, the order in which they were given
({doc}`ADR-0010 </adr/0010-ability-estimation-contract>`). The other estimators give the same
estimates whatever the order of the columns.

An examinee's estimate depends only on the items it answered, so its row gives the same estimate
alone as in any matrix: exactly where it answered every item, and otherwise to the rounding of a sum
over more terms, which can also move a search's last step and change its evaluation count by one,
since the maximum likelihood and weighted likelihood searches, and MAP's under a normal prior, search
every row of a matrix at once with the arithmetic of one row. On these pages, $L_j(\theta)$ is the
likelihood of examinee $j$'s responses $u_{ij}$, the product of $P_i^{u_{ij}} Q_i^{1 - u_{ij}}$ over
the items $i$ it answered, and $I(\theta)$ the test information of those items, both as
{doc}`/methods/models/item-response-functions` defines them; $\mathcal{J}_j(\theta)$, the negative
second derivative of $\log L_j(\theta)$, is the observed information, which depends on the responses
too ({doc}`ml`).

An item with a parameter that is NaN or infinite is an error that names the item. The guarantees on
these pages hold for the parameters and priors a calibration gives. Values whose arithmetic can
leave the range of a double, such as a discrimination above about $5.6 \times 10^{102}$ or a normal
prior with a standard deviation near $10^{-154}$, give NumPy's warnings or SciPy's errors, and an
estimate may then be NaN or differ between a matrix and a row alone
({doc}`ADR-0014 </adr/0014-numerical-domain>`).

| Estimator | Standard error | Responses all correct or all incorrect | No item answered |
|---|---|---|---|
| {doc}`ml` | $1/\sqrt{\mathcal{J}_j(\hat\theta)}$, or $1/\sqrt{I(\hat\theta)}$ | $\pm\infty$, or the bound they point to | NaN |
| {doc}`map` | $1/\sqrt{I(\hat\theta) - (\log\pi)''(\hat\theta)}$, or with $\mathcal{J}_j$ in place of $I$ | finite, within the bounds | the prior's mode |
| {doc}`eap` | the posterior standard deviation | finite | the prior's mean |
| {doc}`wle` | $1/\sqrt{I(\hat\theta)}$, or one of two other formulas | finite, within the bounds | NaN |
| {doc}`number-correct-eap` | the posterior standard deviation given the number correct | finite | the prior's mean |
| {doc}`sequential-bayes` | the standard deviation of the last normal approximation | finite | the prior's mean |

```{eval-rst}
.. autoclass:: irtlib.ability.AbilityEstimates
```

```{toctree}
:maxdepth: 1

ml
map
eap
wle
number-correct-eap
sequential-bayes
```
