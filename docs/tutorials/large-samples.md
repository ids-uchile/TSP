---
file_format: mystnb
kernelspec:
  name: python3
---

# Large samples

With `parallel=True` the tree is grown with several threads. The result is exactly the same.

```{code-cell}
import os
import time

import numpy as np
from TSP import estimate_mi

rng = np.random.default_rng(0)
x = rng.normal(size=1_000_000)
y = x + rng.normal(size=1_000_000)

# The first call compiles the code and measures this machine
estimate_mi(x[:20_000], y[:20_000], parallel=True)

for parallel in (False, True):
    start = time.perf_counter()
    result = estimate_mi(x, y, parallel=parallel)
    seconds = time.perf_counter() - start
    print(f"parallel={parallel}: {seconds:.2f} s, MI = {result[4]:.6f}")
print("CPUs used to build this page:", os.process_cpu_count())
```

## When it uses threads

Threads have a cost, so small samples keep using one. The first time it is needed, TSP measures the number of samples from which two threads are faster than one, and stores it for 30 days in the cache folder of the user:

- macOS: `~/Library/Caches/tsp-mi`
- Linux: `~/.cache/tsp-mi`
- Windows: `%LOCALAPPDATA%\tsp-mi\Cache`

If the machine was busy during the measurement, the number can be too high and threads are used less than they could. Delete the folder to measure it again.

The environment variable `TSP_CACHE_DIR` sets another folder. If it is empty, nothing is stored.

## Many estimates

If you already run many estimates in several processes, leave `parallel=False`. Otherwise, their threads compete for the same CPUs.

In `compute_emi_evolution`, use a larger `stride` first: `stride=10` does a tenth of the work of `stride=1`.
