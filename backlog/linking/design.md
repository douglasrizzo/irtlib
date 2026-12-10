# Linking and Equating: Design

> The module structure and call contracts of the linking project, the maintainer's decisions on
> them, and the map of what it reuses, written on 2026-12-10 against irtlib at `82a80e7` so that
> the project's cards can be worked in parallel. Its lasting parts become ADRs as the cards that
> implement them land (linking 2.1 writes the ADR on linking and equating, linking 1.4 amends
> ADR-0003), and this file is deleted with the last card that needs it. The methods themselves, and
> their sources, are in the [literature review](literature-review.md).

## Terms

- A **form** is a set of items given to a **group** of examinees. Each **calibration** sets its own
  ability scale, by ADR-0008's rules: for marginal maximum likelihood, the group's abilities are
  $N(0, 1)$.
- **Linking** puts the item parameters of two calibrations on one scale. The **new** calibration's
  scale is mapped onto the **base** calibration's by a linear transformation,

  $$\theta_{\text{base}} = A\,\theta_{\text{new}} + B,$$

  which maps each new item to $a/A$, $Ab + B$, $c$ and $d$, and leaves each item's response function
  unchanged. Separate-calibration linking estimates $A$ and $B$ from the **common items**, the items
  both forms contain; calibration-based linking puts the items on one scale in the calibration
  itself, by fixing the common items at their base values or by calibrating both groups at once.
- **Equating** maps the scores of one form to the scores of another once their items are on one
  scale: the true-score and observed-score equating of number-correct scores.
- The **designs** the project covers: common items with nonequivalent groups (each group takes its
  own form, and the forms share items), random groups (equivalent groups, no common items: the
  scales are taken to coincide), and single group (one group takes both forms).

## Decisions

The maintainer's answers of 2026-12-10, which the cards follow:

1. **Scope**: ADR-0001 includes linking and equating for the 1PL to 4PL; kernel equating stays
   outside it, as the parked card [`scope/kernel-equating`](../scope/kernel-equating.md).
2. **Priorities**: no method of the project is needed before the first release; the classical
   methods stay at priority 3.
3. **The 4PL**: every method extends to the 4PL as irtlib's own choice, stated on its method page.
   No source on the shelf treats the 4PL, the 18 papers fetched on 2026-12-10 included; they leave
   $c$ unchanged by the map because it is a probability, and $d$ is one too
   ([literature review](literature-review.md), "The 4PL").
4. **Names**: the coefficients are `slope` and `intercept` in code; formulas keep the literature's
   $A$ and $B$.
5. **The grid of the characteristic-curve criteria**: irtlib's 61 nodes on $[-6, 6]$ with $N(0, 1)$
   masses, the base calibration's own ability distribution. Measured on Kolen and Brennan's
   36-item example (`KB04`) and on a shifted case, it reproduces the criterion integrated over
   $N(0, 1)$ to $10^{-9}$ in $A$ and $B$, where equateIRT's 30 Gauss-Hermite points depart from it
   by up to $4 \times 10^{-4}$ in $A$ (Haebara, `KB04`): their nodes reach $\pm 9.7$ and lie 0.57
   apart at the centre, where 21 equally spaced nodes on $[-4, 4]$, 0.4 apart, already come within
   $6 \times 10^{-6}$. Both differences are far below the coefficients' standard errors; the default
   is the more exact of two integrals of one criterion, and the parity tests pass equateIRT's points
   as a grid (linking 2.3, which records the measurement). Precision costs no speed worth a setting:
   a fit takes about a millisecond on either grid, and a linking runs once per pair of calibrations,
   or once per common item in the jackknife of linking 5.4, so `grid` is the only setting of the
   points.
6. **Symmetry**: the criteria are non-symmetric by default, with `symmetric=True` adding the base
   items mapped onto the new scale. Kim and Kolen (2007, p. 395) recommend the symmetric criteria,
   though in their simulation the non-symmetric ones weighted by the groups' ability distributions
   had the smallest error with normal groups, the symmetric ones next (p. 386); linking 2.3's method
   page states both.
7. **Parity references** (ADR-0003, amended by linking 1.4): mirt 1.48 wherever it implements the
   method, and otherwise one package per method: equateIRT 2.5.2, the package with the most of the
   project's methods, and only where it lacks a method, the one package that has it: plink 1.5-1
   for the symmetric criteria, equateMultiple for the multiple characteristic-curve methods, sirt
   for Haberman's linking and robust linking. The parity library keeps mirt at 1.48 when it
   installs equateIRT, which imports mirt.
8. **The full covariance of a calibration's items** is kept (linking 1.6). Measured with
   equateIRT's `direc` on its `est2pl` and `est3pl` examples and on two mirt calibrations with
   Oakes's standard errors, each item's block alone understates the standard error of $B$ by 29 to
   43% and of $A$ by 7 to 24% under Haebara and Stocking-Lord; over 200 replications of a 2PL
   design (40 items, 15 common, 2000 examinees a form), the full covariance's standard errors
   match the spread of the estimates (Haebara: 0.0414 and 0.0437 against 0.0413 and 0.0430), the
   blocks' fall short (0.0325 and 0.0267).
9. **Each group's ability distribution** is a field of `Calibration`: its mean and standard
   deviation, with their standard errors where estimated.
10. **Fixed parameter calibration** estimates a normal distribution for the new group, its mean and
    standard deviation; Kim's empirical histogram is later work (linking 3.4).
11. **Many forms**: Haberman's linking first.
12. **Robust linking**: first Huynh and Meyer's robust z screen, which flags the drifting common
    items for the caller to drop (linking 5.3), then the least-absolute-values loss for Haebara's
    criterion only (linking 5.5). The weighted moment methods, the area-weighted criterion and a
    robust Stocking-Lord criterion are not planned.
13. **Linking error**: the jackknife over the common items, or clusters of them, of any linking
    method (linking 5.4), reported beside the standard errors of linking 2.4; the double jackknife
    over examinees and items is not planned.

## Modules

| Module | Holds | Layer (`pyproject.toml`, import-linter) |
|---|---|---|
| `irtlib.linking` | The transformation and its result, `Linking`; the separate-calibration methods: the moment methods, the characteristic-curve methods, and, later, many-form and robust linking | with the calibration methods: `cml \| jml \| linking \| mml` |
| `irtlib.equating` | True-score and observed-score equating, and their result, `ScoreEquating` | with fit: `comparison \| equating \| files \| fit` |
| `irtlib.mml` | Calibration-based linking: items fixed at given values, and normal ability distributions whose means and variances are estimated, for one group (fixed parameter calibration) or several (concurrent calibration) | unchanged |
| `irtlib.files`, `irtlib.cli` | Reading and writing a `Linking` and a `ScoreEquating`; `irtlib link` and `irtlib equate` | unchanged |

`irtlib.linking` imports the response functions (`irt`), the grid and priors (`quadrature`), the
bank, the ability estimates and the calibration result, all in lower layers. `irtlib.equating`
imports `linking` only for the standard errors that combine a linking's with the items' (linking
4.3); the point estimates take banks already on one scale.

## Contracts

The sketches below settle names, argument order and defaults; an implementation card may refine a
detail its sources call for, and says so. They follow ADR-0010's shape (one function per method,
settings as keyword arguments, an immutable result) rather than ADR-0006's calibrator classes,
because a linking method keeps no state and has few settings.

### The transformation

```python
@dataclass(frozen=True, slots=True)
class Linking:
  """A linear map of a new calibration's ability scale onto a base's: theta_base = slope * theta_new + intercept."""

  slope: float  # the literature's A
  intercept: float  # the literature's B
  covariance: FloatArray | None  # 2 x 2, of (slope, intercept); None without the calibrations' covariances (linking 2.4)
  method: LinkingMethod  # StrEnum: "mean/mean", "mean/sigma", "haebara", "stocking-lord", ...
  common: tuple[str, ...]  # the common items' names in the new bank, in its order
  criterion: float | None  # the minimized criterion of a characteristic-curve method; None for the moments
  converged: bool  # the minimizer's own report; True for the moments

  def theta(self, theta: npt.ArrayLike) -> FloatArray: ...  # slope * theta + intercept
  def bank(self, bank: ItemBank) -> ItemBank: ...  # each item to a / A, A b + B, c, d; names kept
  def abilities(self, estimates: AbilityEstimates) -> AbilityEstimates: ...  # theta mapped, standard errors times A
```

Linking 2.1 builds this type and its three maps; its tests are closed forms (an item's response
probability at $\theta$ on the new scale equals the mapped item's at $A\theta + B$). A map of a
`Calibration` (its estimates and covariances by the delta method) waits for a card that needs it.

### Separate-calibration methods

```python
def mean_mean(new: ItemBank, base: ItemBank, *, common: Sequence[str]) -> Linking: ...
def mean_sigma(new: ItemBank, base: ItemBank, *, common: Sequence[str]) -> Linking: ...
def haebara(
  new: ItemBank, base: ItemBank, *, common: Sequence[str], grid: QuadratureGrid | None = None,
  log_prior: LogPrior | None = None, symmetric: bool = False,
  loss: HaebaraLoss = HaebaraLoss.SQUARED,  # StrEnum: "squared", "absolute" (linking 5.5)
) -> Linking: ...
def stocking_lord(...the same settings, without loss...) -> Linking: ...
def robust_z(new: ItemBank, base: ItemBank, *, common: Sequence[str], cutoff: float = 2.7) -> RobustZ: ...
def linking_error(
  link: Callable[..., Linking], new: ItemBank, base: ItemBank, *, common: Sequence[str],
  units: Sequence[str] | None = None,
) -> LinkingError: ...
```

- **Common items by name** (ADR-0009: computations use indices, people use names). `common` names
  items present in both banks. It is required rather than defaulting to the names the banks share,
  because a calibration's bank names its items `item_` and the column, so two calibrations of
  different forms share every generated name whatever their items are.
- **Direction**: the new bank is mapped onto the base bank, `new` first, as `bank(new)` reads.
- **The characteristic-curve criteria** sum over the nodes of a grid with masses from a prior, as
  `irtlib.quadrature.prior_masses` computes them: by default irtlib's 61-node grid and the
  $N(0, 1)$ prior, non-symmetric (decisions 5 and 6). Any other points and weights, such as
  equateIRT's Gauss-Hermite points, are a `QuadratureGrid` of those points and weights with a
  uniform prior wide enough to cover them.
- **Robustness and linking error**: `robust_z` returns each common item's robust z, the items it
  keeps, to pass as `common` to any method, and its own `Linking` (linking 5.3); `linking_error`
  reruns a method, its settings bound with `functools.partial`, without each common item or each
  cluster of them in turn (linking 5.4).
- **Failure**: no common item, or fewer than two for mean/sigma, whose standard deviation of one
  difficulty is 0, is refused with an error; a minimizer that does not converge is flagged in
  `converged` with a warning, as ADR-0006 treats a calibration.

### Calibration-based linking

```python
MMLCalibrator(model, *, ..., ability: AbilityDistribution = AbilityDistribution.STANDARD)  # StrEnum
MMLCalibrator.calibrate(responses, start=None, *, fixed: FloatArray | None = None, groups: npt.ArrayLike | None = None)
```

- `fixed`: one row `[a, b, c, d]` per column of the responses, a number where the item is fixed at
  it and NaN where it is estimated; an item is fixed whole, since the M-step estimates the slope
  and intercept, not $b$ (ADR-0007). The M-step's parameter index already marks a fixed parameter
  with $-1$ (`mml.MMLCalibrator._layout`), so fixing an item per row changes the layout, not the
  M-step.
- `ability`: `"standard"`, today's $N(0, 1)$; `"estimated"`, a normal distribution whose mean and
  standard deviation the EM cycles estimate, which is identified only when items are fixed (fixed
  parameter calibration, linking 3.2) or when a reference group fixes the scale (linking 3.3).
- `groups`: one group label per examinee, for concurrent calibration (linking 3.3): every item's
  parameters are shared across the groups, the reference group's (the first label in order of
  appearance) abilities are $N(0, 1)$, and every other group's normal distribution is estimated.
- **The result**: a `Calibration` with, for a marginal likelihood, the ability distribution of each
  group, mean and standard deviation, with their standard errors where estimated (decision 9), and
  the full covariance of the item estimates (decision 8, linking 1.6). Both add fields to ADR-0006's
  result.

### Equating

```python
@dataclass(frozen=True, slots=True)
class ScoreEquating:
  """Each number-correct score of a new form, with its equivalent on a base form."""

  scores: FloatArray  # 0 to the new form's number of items
  equivalents: FloatArray  # on the base form's number-correct scale
  theta: FloatArray | None  # true-score equating: each score's ability, NaN where it has none
  standard_errors: FloatArray | None  # linking 4.3
  method: EquatingMethod  # StrEnum: "true score", "observed score"

def true_score_equating(new: ItemBank, base: ItemBank, *, scores: npt.ArrayLike | None = None) -> ScoreEquating: ...
def observed_score_equating(
  new: ItemBank, base: ItemBank, *, new_population: LogPrior, base_population: LogPrior,
  weight: float = ..., grid: QuadratureGrid | None = None,
) -> ScoreEquating: ...
```

Both take two banks already on one scale; the populations of observed-score equating are the
abilities of the groups that took each form, on that scale (for a linked new form calibrated with
$N(0, 1)$ abilities, $N(B, A^2)$).

## What irtlib reuses

| Need | Code that exists | Card |
|---|---|---|
| Response probabilities on a grid, for the characteristic-curve criteria and the true-score function | `irt.icc`, `irt.log_response_probabilities` | 2.3, 4.1 |
| Derivatives of the response function with respect to $\theta$ and to the item parameters, for the criteria's gradients and the delta method | `irt.icc_derivatives`, `irt.probability_gradient`, `irt.log_likelihood_gradient` | 2.3, 2.4, 4.3 |
| The distribution of the number correct at each ability (the Lord-Wingersky recursion) | `irt.number_correct_probabilities` | 4.2 |
| Grid and prior masses for the criteria's weights and the populations of observed-score equating | `quadrature.QuadratureGrid`, `prior_masses`, `normal_log_prior`, `GridPrior` | 2.3, 4.2 |
| A bracketed root per score, for the ability of each true score | `_search._roots` (Brent's method over brackets) | 4.1 |
| Items by name and their parameters | `ItemBank.names`, `index`, `get_items` | 2.1, 2.2 |
| Transforming ability estimates and their standard errors | `ability.AbilityEstimates` | 2.1 |
| Fixed parameters in the M-step, marked $-1$ in the parameter index | `mml.MMLCalibrator._layout`, `_m_step._m_step` | 3.1 |
| The E-step's posteriors, whose moments update a normal ability distribution | `mml._e_step`, `quadrature.posterior_mean`, `posterior_variance` | 3.2, 3.3 |
| The observed information by Oakes's identity, to extend to the distributions' parameters | `mml._observed_information` | 3.2, 3.3 |
| The covariance of the item estimates | `mml._observed_information` builds the full information, and `_m_step._covariances` inverts it and keeps each item's block (`Calibration.covariances`, ADR-0006) | 1.6, 2.4, 4.3 |
| Drawing responses for recovery tests of a linking design | `drawing.draw_responses`, `ItemBank.generate` | every technique card |
| Printed forms of the new results | `_text.summary`, `table` (ADR-0017) | 2.1, 4.1 |
| Response files with item names, and the bank named after them | `files.read_responses`, `cli._named_bank` | 1.3, 6.1 |

What is missing, beyond the methods: the full covariance of a calibration's item estimates, which
the calibrator computes and then cuts to each item's block (linking 1.6), item names on a
calibration made through the Python API (linking 1.3), and an ability distribution other than
$N(0, 1)$ in marginal maximum likelihood (linking 3.2, 3.3).
