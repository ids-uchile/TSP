---
file_format: mystnb
kernelspec:
  name: python3
---

# Discrete or rounded data

TSP assumes continuous variables, where two samples are never equal. This tutorial shows what happens when they are, and what to do.

## The error

Here $Y$ is a copy of a fair coin $X$ that is wrong 10% of the time. Its MI is 0.531 bits.

```{code-cell}
import numpy as np
from TSP import estimate_mi

rng = np.random.default_rng(0)
x = rng.integers(0, 2, size=20000)
y = np.where(rng.random(20000) < 0.1, 1 - x, x)

try:
    estimate_mi(x, y)
except ValueError as error:
    print(error)
```

Every cell is split at its median. If the values at both sides of the split are equal, there is no way to decide which samples go to each side, and the estimate would be wrong.

A few repeated values are not a problem: the error only appears when a split falls on them.

## Add a small noise

The noise must be smaller than the distance between consecutive values, so it does not mix them. Then, it does not change the true MI:

```{code-cell}
def add_noise(values, step=1.0):
    return values + rng.uniform(0, step, size=values.shape)

estimate = estimate_mi(add_noise(x), add_noise(y))[4]
print(f"Estimate: {estimate:.3f}, true MI: 0.531")
```

For rounded data, `step` is the precision. With one decimal, it is 0.1:

```{code-cell}
u = rng.normal(size=20000)
v = 0.5*u + np.sqrt(0.75)*rng.normal(size=20000)

u_noisy, v_noisy = add_noise(u.round(1), 0.1), add_noise(v.round(1), 0.1)

print(f"Original:          {estimate_mi(u, v)[4]:.3f}")
print(f"Rounded and noisy: {estimate_mi(u_noisy, v_noisy)[4]:.3f}")
```

## When it is not enough

```{warning}
With few symbols and a strong dependence, the estimate is too low even with noise, because the splits at the median do not match the limits between symbols.
```

Two identical coins have an MI of 1 bit, but the estimate is far from it:

```{code-cell}
print(round(estimate_mi(add_noise(x), add_noise(x))[4], 3))
```

If both variables are discrete with few symbols, count the frequency of every pair of symbols instead of using TSP.
