---
file_format: mystnb
kernelspec:
  name: python3
---

# Limits

Every estimator of MI has cases where it fails. These are the ones of TSP.

## High MI is underestimated

With $m$ cells, the estimate cannot be higher than $\log_2 m$, and in practice it stays well below. The number of cells grows slowly with the samples, so more samples help little:

```{code-cell}
:tags: [hide-input]

import matplotlib.pyplot as plt
import numpy as np
from TSP import estimate_mi
from TSP.distributions import ContinuousGaussian

distribution = ContinuousGaussian(seed=0)
true_mi = np.linspace(0, 3, 13)
rng = np.random.default_rng(0)

fig, ax = plt.subplots(figsize=(6, 4))
for n in (2000, 200000):
    z = rng.normal(size=(n, 2))
    estimates = []
    for ami in true_mi:
        rho = distribution.get_parameter(ami)
        estimates.append(estimate_mi(z[:, 0], rho*z[:, 0] + np.sqrt(1 - rho**2)*z[:, 1])[4])
    ax.plot(true_mi, estimates, marker="o", label=f"{n:,} samples")
ax.plot(true_mi, true_mi, color="#666666", linewidth=1, linestyle="--", label="True MI")
ax.set(xlabel="True MI (bits)", ylabel="Estimated MI (bits)", title="Gaussian variables")
ax.legend();
```

Up to around half a bit the estimate is close. Above that, use it to compare or to rank dependences, not as the exact value.

## Small samples find dependences that do not exist

With few samples the pruning is not reliable, and independent variables can have an estimate above 0:

```{code-cell}
:tags: [hide-input]

sizes = [100, 200, 500, 1000, 2000, 5000]
false_positives = [
    100*np.mean([estimate_mi(*rng.normal(size=(2, n)))[4] > 0 for _ in range(100)]) for n in sizes
]

fig, ax = plt.subplots(figsize=(6, 3.5))
bars = ax.bar([f"{n:,}" for n in sizes], false_positives, width=0.6)
ax.bar_label(bars, fmt="%.0f%%", color="#191919", padding=2)
ax.grid(axis="x", visible=False)
ax.set(xlabel="Number of samples", ylabel="Estimates above 0 (%)", ylim=(0, 110),
       title="Independent variables, 100 repetitions");
```

Below 1000 samples, do not take an estimate above 0 as proof of a dependence.

## Several dimensions

The tree has around $\log_2(1/b_n)$ levels: 6 with 2000 samples, 7 with 200,000. With more dimensions than levels, some of them are never split and what they say is lost, see [several dimensions](../tutorials/several-dimensions.md).

## Repeated values

They are rejected when a split falls on them. If both variables are discrete, `discrete_mi` is a better choice, see [discrete or rounded data](../tutorials/discrete-data.md).

## The order of the variables

MI is symmetric, but the estimate is not exactly: $X$ is split before $Y$, so swapping them changes the value slightly.
