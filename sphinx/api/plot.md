# Plots -- {mod}`irtlib.plot`

```{eval-rst}
.. automodule:: irtlib.plot
```

## Items

```{eval-rst}
.. autofunction:: irtlib.plot.item_curve

.. autofunction:: irtlib.plot.item_envelope

.. autoclass:: irtlib.plot.Curve
```

## Test functions

```{eval-rst}
.. autofunction:: irtlib.plot.bank_information

.. autofunction:: irtlib.plot.standard_error

.. autofunction:: irtlib.plot.expected_score

.. autofunction:: irtlib.plot.reliability

.. autofunction:: irtlib.plot.relative_efficiency
```

## Examinees

```{eval-rst}
.. autofunction:: irtlib.plot.item_person_map

.. autofunction:: irtlib.plot.ability_histogram

.. autofunction:: irtlib.plot.likelihood

.. autofunction:: irtlib.plot.prior_posterior

.. autofunction:: irtlib.plot.population_posterior

.. autofunction:: irtlib.plot.precision

.. autofunction:: irtlib.plot.number_correct_conversion
```

## Fit

The plots of {doc}`item fit </methods/fit/index>` and of person fit: how the responses agree with the
calibrated items, item by item and examinee by examinee.

```{eval-rst}
.. autofunction:: irtlib.plot.empirical_icc

.. autofunction:: irtlib.plot.sx2_item

.. autofunction:: irtlib.plot.pathway_map

.. autofunction:: irtlib.plot.invariance

.. autofunction:: irtlib.plot.person_profile

.. autofunction:: irtlib.plot.person_fit_map
```

## Calibration diagnostics

The plots of a calibration: how close its estimates come to the items a simulation drew the
responses from, how precise they are and how its algorithm or its chains converged; and how close
ability estimates come to the abilities the responses were drawn at.

```{eval-rst}
.. autofunction:: irtlib.plot.parameter_recovery

.. autofunction:: irtlib.plot.item_estimates_ci

.. autoclass:: irtlib.plot.Parameter

.. autofunction:: irtlib.plot.estimator_bias

.. autofunction:: irtlib.plot.convergence

.. autofunction:: irtlib.plot.mcmc_trace
```

## Screening

```{eval-rst}
.. autofunction:: irtlib.plot.number_correct_histogram

.. autofunction:: irtlib.plot.rest_score_curve

.. autofunction:: irtlib.plot.item_statistics
```

## References

```{bibliography}
:filter: docname in docnames
```
