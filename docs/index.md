# TSP: mutual information from samples

**TSP** estimates the mutual information (MI) between two continuous random variables, or random vectors, from their samples. It learns a tree-structured partition of the space from the data and prunes it, so the estimate adapts to the dependence between the variables and is usually exactly 0 when they are independent.

```{admonition} Developed by IDS, Universidad de Chile
:class: important

TSP is developed by the **[Information and Decision Systems Group (IDS)](https://ingenieria.uchile.cl/portal/investigacion/presentacion/laboratorios/90774/laboratorio-de-informacion-y-decision)** of the **Universidad de Chile**, at the Department of Electrical Engineering, Faculty of Physical and Mathematical Sciences (FCFM). It implements the method of [Silva and Narayanan (2012)](about.md#how-to-cite).
```

```python
import numpy as np
from TSP import TSP

rng = np.random.default_rng(0)
x = rng.normal(size=(5000, 1))
y = x + rng.normal(size=(5000, 1))

tsp = TSP()
tsp.grow(x, y)
tsp.regularize()
print(tsp.plain_reg_emi())  # In bits; the true value is 0.5
```

## Where to go

- **New here?** [Install the package](installation.md) and follow [your first estimate](tutorials/first-estimate.md).
- **Discrete or rounded data?** Read [this tutorial](tutorials/discrete-data.md) first, the estimator needs some noise in them.
- **Vectors or large samples?** See [several dimensions](tutorials/several-dimensions.md) and [large samples](tutorials/large-samples.md).
- **Can I trust the number?** See [how it works](guide/how-it-works.md) and [its limits](guide/limits.md).

```{toctree}
:hidden:
:caption: Start

installation
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials/first-estimate
tutorials/discrete-data
tutorials/several-dimensions
tutorials/large-samples
```

```{toctree}
:hidden:
:caption: Guide

guide/how-it-works
guide/parameters
guide/limits
```

```{toctree}
:hidden:
:caption: Reference

reference/estimator
reference/distributions
reference/plots
```

```{toctree}
:hidden:
:caption: Project

about
```
