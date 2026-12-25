---
file_format: mystnb
kernelspec:
  name: python3
---

# Discrete or rounded data

TSP assumes continuous variables, where two samples are never equal. What to do when they are depends on your data:

| Your data | Use |
|---|---|
| Both variables are discrete | [`discrete_mi`](#two-discrete-variables) |
| One is discrete and the other continuous | [TSP, with noise in the discrete one](#one-discrete-and-one-continuous) |
| Continuous, but rounded | [TSP, with noise](#rounded-data) |

## Two discrete variables

Here $Y$ is a copy of a fair coin $X$ that is wrong 10% of the time. Its MI is 0.531 bits. TSP detects that both are discrete:

```{code-cell}
import numpy as np
from TSP import discrete_mi, estimate_mi

rng = np.random.default_rng(0)
x = rng.integers(0, 2, size=20000)
y = np.where(rng.random(20000) < 0.1, 1 - x, x)

try:
    estimate_mi(x, y)
except ValueError as error:
    print(error)
```

`discrete_mi` counts how many times each pair of values appears:

```{code-cell}
print(f"{discrete_mi(x, y):.3f}")
```

It needs several samples for every possible pair of values. TSP suggests it when there are at least 5 per pair, where it had a lower error than TSP in our tests.

You can still use TSP by adding noise to both, but the estimate can be much lower than the true MI. Two identical coins have an MI of 1 bit:

```{code-cell}
def add_noise(values, step=1.0):
    return values + rng.uniform(0, step, size=values.shape)

print(f"Counting:       {discrete_mi(x, x):.3f}")
print(f"TSP with noise: {estimate_mi(add_noise(x), add_noise(x))[4]:.3f}")
```

```{note}
TSP cannot detect discrete variables if they already have noise, because no value is repeated.
```

## One discrete and one continuous

Add noise only to the discrete variable. It must be smaller than the distance between consecutive values, so it does not mix them. Then, it does not change the true MI.

Here $X$ depends on which of 2 groups the sample belongs to, and the true MI is 0.5 bits:

```{code-cell}
from TSP.distributions import Mixed

group = rng.integers(1, 3, size=20000)
value = rng.random(20000)
value[value > 0.5] += 0.5*(group[value > 0.5] - 1)

print(f"True MI:  {Mixed(seed=0).get_ami(0.5, n_symbols=2):.3f}")
print(f"Estimate: {estimate_mi(value, add_noise(group))[4]:.3f}")
```

```{warning}
The estimate detects the dependence, but it is too low: the splits at the median do not match the limits between groups, and the noise uses part of the cells. Use it to compare variables, not as the exact value.
```

## Rounded data

A continuous variable with few decimals has many repeated values. Add noise with the size of the precision; with one decimal, it is 0.1:

```{code-cell}
u = rng.normal(size=20000)
v = 0.5*u + np.sqrt(0.75)*rng.normal(size=20000)
u_noisy, v_noisy = add_noise(u.round(1), 0.1), add_noise(v.round(1), 0.1)

print(f"Original:          {estimate_mi(u, v)[4]:.3f}")
print(f"Rounded and noisy: {estimate_mi(u_noisy, v_noisy)[4]:.3f}")
```

A few repeated values are not a problem: the error only appears when a split falls on them.
