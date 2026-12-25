---
file_format: mystnb
kernelspec:
  name: python3
---

# Several dimensions

$X$ and $Y$ can be random vectors. This tutorial shows how to estimate their MI, and why the order of the splits matters.

## Vectors

Each column is a dimension. Here $X$ has 8 dimensions, but only the first one is related to $Y$. The true MI is 1.161 bits.

```{code-cell}
import numpy as np
from TSP import estimate_mi

rng = np.random.default_rng(0)
x = rng.normal(size=(5000, 8))
y = x[:, :1] + 0.5*rng.normal(size=(5000, 1))

print(round(estimate_mi(x, y)[4], 3))
```

The dependence is detected, but the value is much lower than the true one. The tree only has a few levels, and most of them are used in dimensions that say nothing about $Y$.

## The order of the splits

Every level of the tree splits one dimension. `split_order` sets which one:

| `split_order` | Order for a 3D $X$ and a 1D $Y$ |
|---|---|
| `"alternate"` (default) | $X_0, Y_0, X_1, X_2$ |
| `"sequential"` | $X_0, X_1, X_2, Y_0$ |
| `"random"` | A random permutation, repeatable with `seed` |
| `(0, 3, 1, 3, 2, 3)` | $X_0, Y_0, X_1, Y_0, X_2, Y_0$ |

The list is repeated until the cells are small enough. In a custom order the dimensions of $Y$ are numbered after those of $X$; every dimension must be there, and it can be repeated.

```{warning}
If no dimension of $X$, or none of $Y$, is split, the estimate is 0 even if they are dependent.
```

With 5000 samples the tree has 6 levels, so `"sequential"` never gets to $Y$:

```{code-cell}
print(estimate_mi(x, y, split_order="sequential")[4])
```

## Use what you know

If you know which dimensions matter, put them first and repeat them:

```{code-cell}
order = (0, 8) * 3 + tuple(range(1, 8))
print(round(estimate_mi(x, y, split_order=order)[4], 3))
```

It is better to leave out the dimensions that do not matter:

```{code-cell}
print(round(estimate_mi(x[:, :1], y)[4], 3))
```

```{note}
Choosing the order that gives the highest MI on the same samples makes the estimate optimistic. Choose it from what you know of the problem, or with other samples.
```
