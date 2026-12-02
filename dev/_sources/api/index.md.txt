# API Reference

```{eval-rst}
.. automodule:: irtlib
```

Each object is documented at its public import path. The item bank, {class}`irtlib.ItemBank`, and
its model, {class}`irtlib.IrtModel`, come from {mod}`irtlib`; everything else comes from its module.
The modules of the methods are documented on their method pages:

| Module | Page |
|---|---|
| {mod}`irtlib.irt` | {doc}`/methods/models/item-response-functions` |
| {mod}`irtlib.quadrature` | {doc}`/methods/models/quadrature` |
| {mod}`irtlib.mml`, {mod}`irtlib.mcmc`, {mod}`irtlib.cml`, {mod}`irtlib.jml` | {doc}`/methods/calibration/index` |
| {mod}`irtlib.ability` | {doc}`/methods/ability/index` |
| {mod}`irtlib.fit` | {doc}`/methods/fit/index` |
| {mod}`irtlib.comparison` | {doc}`/methods/comparison` |
| {mod}`irtlib.classical` | {doc}`/methods/classical` |

The pages below document the rest: the item bank, the result and the response-matrix checks that the
calibrators share, the files of the responses, the ability estimates and a calibration, the `irtlib`
command that calibrates, scores and checks fit from a shell, drawing responses from the model, the
plots, and the array types of the signatures.

```{toctree}
:maxdepth: 2

bank
calibration
files
cli
drawing
plot
typing
```
