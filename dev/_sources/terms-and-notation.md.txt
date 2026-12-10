# Terms and Notation

The irtlib documentation uses one term for each concept. This page lists each term with the synonyms
you may know from the literature and the name to look for in the API, then the symbols that the
formulas use.

## Examinees and Items

examinee
: The person who answers a test's items. Also called *respondent*, *subject* or *person*. In the API
  an examinee is a row of the response matrix.

ability $\theta$
: The characteristic a test measures, on a continuous scale. Also called *proficiency*, *latent
  trait* or *person parameter*. In the API: `theta`.

ability estimate $\hat{\theta}$
: The estimate of an examinee's ability from its responses. In the API: the `theta` of an
  {class}`~irtlib.ability.AbilityEstimates`.

item
: One question of a test, scored correct or incorrect. In the API an item is a column of the
  response matrix and a row $[a, b, c, d]$ of an item matrix, `items`; in an item bank it also has a
  *name*, unique in its bank (`name`).

item bank
: The calibrated items of a test, with their names. Also called *item pool*. In the API:
  {class}`irtlib.ItemBank`, which holds $M$ items, `n_items`, and their `names`.

logistic models
: The item response models irtlib implements: the one-, two-, three- and four-parameter logistic
  models (1PL to 4PL). The 1PL with every discrimination equal to 1 is the *Rasch model*. In the API:
  {class}`irtlib.IrtModel`, and an item bank's `model`.

discrimination $a_i$
: How sharply item $i$ separates examinees of lower and higher ability: the slope of its
  characteristic curve. Also called the *slope parameter*. `ItemBank.discrimination`.

scaling constant $D$
: A constant that some sources and programs multiply each discrimination by, so that the logistic
  models approximate the normal ogive models ({doc}`/methods/models/item-response-functions`). Also
  called the *scaling factor*. irtlib's models have none, which is $D = 1$. In the API: the `D`
  argument of {class}`irtlib.ItemBank`, {meth}`~irtlib.ItemBank.from_csv` and
  {meth}`~irtlib.ItemBank.to_csv`.

difficulty $b_i$
: The ability at which item $i$'s characteristic curve is steepest, on the same scale as $\theta$.
  Also called the *location* or *threshold*. `ItemBank.difficulty`.

guessing parameter $c_i$
: The lower asymptote of item $i$'s characteristic curve: the probability that an examinee of very
  low ability answers correctly. Also called the *pseudo-guessing parameter*.
  `ItemBank.pseudo_guessing`; 0 under the 1PL and 2PL.

upper asymptote $d_i$
: The upper asymptote of item $i$'s characteristic curve: the probability that an examinee of very
  high ability answers correctly. $1 - d_i$ is called the *slipping* or *carelessness* parameter.
  `ItemBank.upper_asymptote`; 1 under every model but the 4PL.

item characteristic curve $P_i(\theta)$
: The probability of a correct response to item $i$ at ability $\theta$. Also called the *item
  response function* (IRF). {func}`irtlib.irt.icc`.

item information $I_i(\theta)$
: The Fisher information of a response to item $i$ about the ability at $\theta$.
  {func}`irtlib.irt.information`.

test information $I(\theta)$
: The sum of the information of a set of items. {func}`irtlib.irt.total_information`.

observed information $\mathcal{J}_j(\theta)$
: The negative second derivative of the log-likelihood of examinee $j$'s responses at $\theta$. Unlike
  the test information, it depends on the responses; the two are equal when every item answered has
  $c_i = 0$ and $d_i = 1$. Also called the *observed Fisher information*.
  {class}`irtlib.ability.Information`.

standard error $SE(\hat{\theta})$
: The uncertainty of an ability estimate, on the scale of $\theta$. Also called the *standard error
  of estimation* (SEE) or *standard error of measurement* (SEM). Each estimator computes it by its
  own formula; for maximum likelihood it is $1/\sqrt{\mathcal{J}_j(\hat{\theta})}$ by default. In
  the API: the `standard_errors` of an {class}`~irtlib.ability.AbilityEstimates`, and
  {func}`irtlib.irt.see`, from the test information.

## Responses

response $u_{ij}$
: Examinee $j$'s response to item $i$: 1 if correct, 0 if not.

response matrix
: The responses of a sample of examinees, with one row per examinee and one column per item, and NaN
  where an examinee did not answer an item. Also called the *data matrix*. In the API: `responses`.
  The responses are *complete* when no entry is missing.

number correct
: The number of items an examinee answered correctly. Also called the *raw score*, *number-correct
  score*, *sum score* or *summed score*. In the API: {func}`irtlib.irt.number_correct_probabilities`
  gives the probability of each number correct at an ability, and
  {func}`irtlib.ability.number_correct_eap` the EAP estimate of each.

rest score
: An examinee's number correct on the items other than the one in question.

proportion correct
: The share of the examinees who answered an item that answered it correctly. Also called the
  item's *p-value*. In the API: {func}`~irtlib.classical.proportion_correct`.

item-rest correlation
: The correlation of an item's responses with the examinees' rest scores, a point-biserial
  correlation. In the API: {func}`~irtlib.classical.item_rest_correlation`.

## Calibration

calibration
: Estimating the items' parameters from a response matrix. Also called *item parameter estimation*.
  These pages never say "estimation" alone where calibration and ability estimation could be
  confused.

calibrator
: An object that calibrates items by one method: {class}`~irtlib.mml.MMLCalibrator`,
  {class}`~irtlib.mcmc.MCMCCalibrator`, {class}`~irtlib.cml.CMLCalibrator` or
  {class}`~irtlib.jml.JMLCalibrator`. Its `calibrate` method returns a
  {class}`~irtlib.calibration.Calibration`.

marginal, conditional and joint likelihood
: The likelihoods the maximum likelihood methods maximize: with the abilities integrated out over a
  population distribution (marginal), given each examinee's number correct (conditional), or given
  every examinee's ability, estimated with the items (joint). The methods are *marginal maximum
  likelihood* (MML), *conditional maximum likelihood* (CML) and *joint maximum likelihood* (JML).
  In the API: {class}`~irtlib.calibration.Likelihood`.

Markov chain Monte Carlo
: Calibration by drawing the abilities and the item parameters, in turn, from their posterior given
  the responses (MCMC). A *chain* is one sequence of such *draws*, from its own starting values; its
  first iterations, the *burn-in*, are discarded. In the API: {class}`~irtlib.mcmc.MCMCCalibrator`,
  whose result keeps the `draws` of every chain.

potential scale reduction
: The factor by which the spread of a parameter's draws could still shrink if the chains ran on:
  near 1 once the chains agree. Also called *R-hat* or the *Gelman-Rubin statistic*. In the API:
  {func}`~irtlib.mcmc.potential_scale_reduction`.

quadrature grid
: The abilities that calibration and ability estimation integrate over, the *nodes* $X_q$,
  $q = 1, \dots, Q$, each with a weight. Also called *quadrature points*. In the API:
  {class}`~irtlib.quadrature.QuadratureGrid`.

ability prior
: A density of ability: the population distribution that marginal maximum likelihood integrates
  over, or the prior of a Bayesian ability estimate. Its *mass* $A_q$ at node $X_q$ is proportional
  to the node's weight times the density there, and the masses sum to 1. In the API:
  {func}`~irtlib.quadrature.normal_log_prior`, {func}`~irtlib.quadrature.prior_masses`.

item priors
: Priors on the item parameters, under which the calibrated parameters are *Bayes modal* estimates:
  they maximize the likelihood times the priors. Markov chain Monte Carlo draws from the posterior
  they give. In the API: {class}`~irtlib.mml.Priors`.

cycle
: One round of a calibration's algorithm, such as an EM cycle or an iteration of a chain. In the
  API: the `cycles` of a {class}`~irtlib.calibration.Calibration`; `converged` says whether its
  stopping rule was met, or its chains agree.

## Ability Estimation

ability estimation
: Estimating each examinee's ability from its responses to items of known parameters.

estimator
: A method of ability estimation: maximum likelihood (ML), maximum a posteriori (MAP, also called
  *Bayes modal*), expected a posteriori (EAP), Warm's weighted likelihood (WLE) or Owen's sequential
  Bayesian estimate. In the API: the functions of {mod}`irtlib.ability`.

posterior
: An examinee's distribution of ability given its responses: proportional to the prior times the
  likelihood. In the API: {func}`~irtlib.quadrature.posterior`, over the nodes of a grid. The
  posterior of the item parameters, which Markov chain Monte Carlo draws from, is their distribution
  given the responses in the same way.

expected posterior variance
: The variance an examinee's posterior is expected to have after one more response to an item,
  averaged over a correct and an incorrect response, each weighted by the probability the posterior
  predicts for it. In the API:
  {func}`~irtlib.quadrature.expected_posterior_variance`.

## Checking a Calibration

item fit
: How well the responses a calibration predicts for an item match those observed. In the API:
  {func}`~irtlib.fit.s_x2` and {func}`~irtlib.fit.mean_squares`.

person fit
: How well an examinee's responses match their expectations at the examinee's ability. In the API:
  {func}`~irtlib.fit.person_mean_squares`.

model comparison
: Whether a model with more parameters fits enough better to justify them. In the API: the
  functions of {mod}`irtlib.comparison`.

## Notation

| Symbol | Meaning | In the API |
|---|---|---|
| $\theta$ | ability | `theta` |
| $\hat{\theta}$ | ability estimate | `AbilityEstimates.theta` |
| $i$ | item index, a column of the response matrix | `item` |
| $j$ | examinee index, a row of the response matrix | |
| $M$ | number of items | `ItemBank.n_items` |
| $N$ | number of examinees | |
| $M_j$ | number of items examinee $j$ answered | |
| $a_i$, $b_i$, $c_i$, $d_i$ | discrimination, difficulty, guessing parameter and upper asymptote of item $i$ | `discrimination`, `difficulty`, `pseudo_guessing`, `upper_asymptote` |
| $D$ | scaling constant | `D` |
| $P_i(\theta)$ | probability of a correct response to item $i$ | {func}`irtlib.irt.icc` |
| $Q_i(\theta)$ | $1 - P_i(\theta)$, probability of an incorrect response | |
| $I_i(\theta)$ | information of item $i$ | {func}`irtlib.irt.information` |
| $I(\theta)$ | test information, $\sum_i I_i(\theta)$ | {func}`irtlib.irt.total_information` |
| $\mathcal{J}_j(\theta)$ | observed information of examinee $j$'s responses, $-\partial^2 \log L_j(\theta) / \partial \theta^2$ | `se="observed"` |
| $SE(\hat{\theta})$ | standard error of the ability estimate | `standard_errors` |
| $u_{ij}$ | examinee $j$'s response to item $i$: 1 if correct, 0 if not | an entry of `responses` |
| $N_i$, $s_i$ | number of examinees who answered item $i$, and number who answered it correctly | |
| $p_i$ | proportion correct of item $i$, $s_i / N_i$ | {func}`~irtlib.classical.proportion_correct` |
| $R_{ij}$ | examinee $j$'s rest score for item $i$ | |
| $r_i$ | item-rest correlation of item $i$ | {func}`~irtlib.classical.item_rest_correlation` |
| $L_j(\theta)$ | likelihood of examinee $j$'s responses at ability $\theta$ | |
| $S_k(\theta)$ | probability of a number correct of $k$ at ability $\theta$ | {func}`irtlib.irt.number_correct_probabilities` |
| $\bar S_k$ | probability of a number correct of $k$ over the prior | `NumberCorrectEstimates.probability` |
| $\pi(\theta)$ | prior density of ability | the `log_prior` argument |
| $X_q$ | node $q$ of the quadrature grid | `QuadratureGrid.nodes` |
| $A_q$ | prior mass at node $X_q$ | {func}`~irtlib.quadrature.prior_masses` |
| $Q$ | number of nodes | |
| $g_j(X_q)$ | examinee $j$'s posterior mass at node $X_q$ | {func}`~irtlib.quadrature.posterior` |
| $\tilde{P}_{ij}$ | probability of a correct response to item $i$ that examinee $j$'s posterior predicts | |
| $\mathrm{Var}_j(\theta \mid u_{ij} = u)$ | variance of examinee $j$'s posterior after a response $u$, not yet given, to item $i$ | |
| $\mu_n$, $\sigma_n$ | mean and standard deviation of the sequential Bayesian estimate's normal approximation after $n$ responses | `theta`, `standard_errors` after the last |
| $\beta$, $\beta_i$ | the item parameters drawn by Markov chain Monte Carlo, and those of item $i$ | |
| $t$ | an iteration of a chain | |
| $m$, $n$ | number of chains, and of draws each keeps | `chains`, `draws.shape[1]` |
| $B/n$, $W$ | variance between the chains' means, and mean variance within the chains | |
| $\hat V$, $df$ | pooled variance of the draws, and its degrees of freedom | |
| $\sqrt{\hat R}$ | potential scale reduction | {func}`~irtlib.mcmc.potential_scale_reduction` |

$Q$ alone is the number of nodes, and $Q_i(\theta)$, with its subscript, the probability of an
incorrect response. $n$ is the number of draws of a chain, and in $\mu_n$ and $\sigma_n$ the number
of responses taken. $I$ always denotes information, never a set of items.
