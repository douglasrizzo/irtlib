# Calibration

Calibration estimates the items' parameters, with the covariance of each item's estimates and their
standard errors, from a response matrix.
irtlib has four methods, each a calibrator configured at construction whose `calibrate` method
returns a {class}`~irtlib.calibration.Calibration`
({doc}`ADR-0006 </adr/0006-calibrator-contract>`). They differ in what they do with the examinees'
abilities, which are unknown too:

| Method | Models | The abilities | Missing responses | Scale |
|---|---|---|---|---|
| {doc}`mml` | 1PL to 4PL, with optional priors | integrated out over a normal population | taken | abilities $N(0, 1)$ |
| {doc}`mcmc` | 1PL to 3PL, with a prior on every parameter | drawn with the items from a normal population, and left aside | taken | abilities $N(0, 1)$ |
| {doc}`cml` | Rasch | conditioned out, on each number correct | refused | difficulties summing to 0 |
| {doc}`jml` | Rasch, 2PL | estimated with the items, and returned | refused | Rasch: difficulties with mean 0; 2PL: abilities with mean 0 and standard deviation 1 |

The scales follow {doc}`ADR-0008 </adr/0008-scale-priors-fixed-parameters>`, so the 1PL of marginal
maximum likelihood and Markov chain Monte Carlo, with one estimated slope and abilities $N(0, 1)$,
and the Rasch model of the other two compare only after a linear change of the ability scale. Markov
chain Monte Carlo keeps its chains' draws after the burn-in, and summarizes them by their means and
covariances; its estimates agree with those of marginal maximum likelihood under the same priors, at
a far higher cost, as {doc}`its page <mcmc>` shows with sources and measurements. S-X² and
model comparison take a calibration's result only when its likelihood is marginal, as those of
these two methods are; the item mean squares take any calibration of the 1PL with the caller's
abilities.

```{toctree}
:maxdepth: 1

mml
mcmc
cml
jml
```
