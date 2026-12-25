# Parameters

The defaults are a good start. If you change them, do it before looking at the result you want to report.

| Parameter | Default | Increase it to |
|---|---|---|
| `lambda_factor` ($\lambda$) | `2.3e-5` | Prune more: fewer false dependences, but weak ones are lost |
| `w_bn` ($w$) | `0.05` | Have fewer and larger cells: less noise, but less detail |
| `l_bn` ($l$) | `0.167` | Have more cells as the samples grow. It must be in $(0, 1/3)$ |
| `split_order` | `"alternate"` | See [several dimensions](../tutorials/several-dimensions.md) |
| `parallel` | `False` | See [large samples](../tutorials/large-samples.md) |

## Choosing `lambda_factor`

The effect of $\lambda$ is larger with few samples. With 500 samples of Gaussian variables, in 1000 repetitions:

| `lambda_factor` | Independent variables give exactly 0 | A correlation of 0.2 is detected |
|---|---|---|
| `2e-5` | 71% | 95% |
| `2.3e-5` | 85% | 89% |
| `2.5e-5` | 91% | 82% |

With 5000 samples, the three values give the right answer at least 99% of the time.
