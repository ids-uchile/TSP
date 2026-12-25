<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/ids-logo-dark.svg">
  <img src="docs/_static/ids-logo.svg" alt="Information and Decision Systems Group (IDS), Universidad de Chile" width="180">
</picture>

# TSP
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


Data-driven Mutual Information Estimator based on regularized tree-structured partitions.

Developed by the **[Information and Decision Systems Group (IDS)](https://ingenieria.uchile.cl/portal/investigacion/presentacion/laboratorios/90774/laboratorio-de-informacion-y-decision)**, **Universidad de Chile**.

Documentation and tutorials: [ids-uchile.github.io/TSP](https://ids-uchile.github.io/TSP/)

## Installation

This package now counts with [`uv`](https://docs.astral.sh/uv/), this makes installation of the dependencies very easy. If you have `uv` already installed, you just need to run:

```
uv sync
```

This command will automatically generate a virtual environment with all that is needed for correctly executing the `TSP` module. Run the tests with `uv run pytest`.

## Usage
- Python package `TSP` example of use.
```Python
import numpy as np

# Import the package
from TSP import TSP

# Initialize NumPy arrays of shape (n_samples, dim) with samples of each variable
X = np.array([...]).reshape(-1, 1)
Y = np.array([...]).reshape(-1, 1)

# Initialize the TSP with its parameters
l_bn = 0.167
w_bn = 5e-2
reg_factor = 2.3e-5
tsp = TSP(l_bn, w_bn, reg_factor)

# Set observations to the estimator
tsp.grow(X, Y)

# Get TSP size and estimated mutual information
size = tsp.size()
emi = tsp.emi()

# Regularize the TSP mutual information estimator
tsp.regularize()

# Get the regularized TSP size and estimated mutual information
reg_size = tsp.reg_size()
reg_emi = tsp.reg_emi()  # Minus the complexity penalty
plain_reg_emi = tsp.plain_reg_emi()  # Without subtracting it

# Visualize the space partitions in a 2D scenario
tsp.visualize(X, Y)
```

### Split order
With multivariate samples, `split_order` sets the order in which the dimensions are split. The dimensions of `Y` are numbered after those of `X`.

- `"alternate"` (default): one dimension of `X`, one of `Y`, and so on.
- `"sequential"`: every dimension of `X`, then every dimension of `Y`.
- `"random"`: a random permutation, use `seed` to repeat it.
- A sequence of indices, e.g., `TSP(split_order=(0, 2, 1, 2))` for a 2D `X` and a 1D `Y`.

The tree only has a few levels (6 for 2000 samples with the default parameters), so the dimensions that come later may not be split. If no dimension of `X`, or none of `Y`, is split, the estimate is 0.

### Parallel growth
`TSP(parallel=True)` grows the tree with several threads when there are enough samples to benefit from it. The results are the same. `estimate_mi` and `compute_emi_evolution` accept it too.

Each machine measures how many samples are enough the first time it is needed, which takes a fraction of a second, and stores that number for 30 days in the cache folder of the user (`~/Library/Caches/tsp-mi` in macOS, `~/.cache/tsp-mi` in Linux). Delete the folder to measure it again. Set the environment variable `TSP_CACHE_DIR` to use another folder, or to an empty value to not store anything.

## Reference
[[1](https://sail.usc.edu/publications/files/silva_tit_2012.pdf)] Silva, J. F., & Narayanan, S. (2012). **Complexity-Regularized Tree-Structured Partition for Mutual Information Estimation**. *IEEE Transactions on Information Theory, 58*(3), 1940-1952.

