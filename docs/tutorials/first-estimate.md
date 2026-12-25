---
file_format: mystnb
kernelspec:
  name: python3
---

# Your first estimate

This tutorial estimates the MI of two variables whose true MI is known, and explains each of the values that TSP gives.

## Samples with a known answer

`TSP.distributions` has joint distributions with an analytical MI. Here $X$ and $Y$ are Gaussian with a correlation of 0.7:

```{code-cell}
from TSP.distributions import ContinuousGaussian

distribution = ContinuousGaussian(seed=0)
distribution.set_parameter(0.7)
data = distribution.gen_data(5000)

x, y = data[:, :1], data[:, 1:]
print("True MI:", round(distribution.get_ami(0.7), 3), "bits")
```

The samples are 2D arrays with one row per sample and one column per dimension, so `x` and `y` have shape `(5000, 1)`.

## Estimate

```{code-cell}
from TSP import TSP

tsp = TSP()
tsp.grow(x, y)
tsp.regularize()

print(f"Full tree:        {tsp.emi():.3f} bits, {tsp.size()} cells")
print(f"Pruned tree:      {tsp.plain_reg_emi():.3f} bits, {tsp.reg_size()} cells")
print(f"Pruned - penalty: {tsp.reg_emi():.3f} bits")
```

`grow` splits the space into cells with a similar number of samples, and `regularize` keeps only the splits that are worth it.

## Which value should I use?

| Method | What it is | Use it |
|---|---|---|
| `plain_reg_emi()` | MI of the pruned tree | By default |
| `reg_emi()` | The same, minus the penalty for the size of the tree | As a conservative value; it tends to be low |
| `emi()` | MI of the full tree | To compare. With independent variables it is above 0 |

With independent variables, pruning removes the whole tree and both regularized values are 0:

```{code-cell}
import numpy as np

rng = np.random.default_rng(0)
independent = TSP()
independent.grow(rng.normal(size=(5000, 1)), rng.normal(size=(5000, 1)))
independent.regularize()
print(f"Full tree:   {independent.emi():.4f}")
print(f"Pruned tree: {independent.plain_reg_emi()}")
```

## See the partition

With one dimension per variable, `visualize` draws the cells of the full tree. They are smaller where there are more samples:

```{code-cell}
tsp.visualize(x, y)
```

## In a single call

`estimate_mi` does all of the above, and also accepts 1D arrays:

```{code-cell}
from TSP import estimate_mi

reg_emi, reg_size, emi, size, plain_reg_emi = estimate_mi(data[:, 0], data[:, 1])
print(round(plain_reg_emi, 3))
```

## More samples

`compute_emi_evolution` repeats the estimate with more and more samples, which shows whether it has settled:

```{code-cell}
import matplotlib.pyplot as plt
from TSP import compute_emi_evolution

evolution = compute_emi_evolution(data[:, 0], data[:, 1], stride=50)

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(evolution[0], evolution[5], label="Pruned tree")
ax.plot(evolution[0], evolution[1], label="Pruned tree - penalty")
ax.axhline(distribution.get_ami(0.7), color="#666666", linewidth=1,
           linestyle="--", label="True MI")
ax.set(xlabel="Number of samples", ylabel="MI (bits)", ylim=(0, 0.7))
ax.legend(ncols=3, loc="lower right");
```
