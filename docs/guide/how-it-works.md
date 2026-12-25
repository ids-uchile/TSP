# How it works

TSP implements the estimator of [Silva and Narayanan (2012)](../about.md#how-to-cite). The equation numbers are those of the paper.

## 1. Grow the tree

The space of $(X, Y)$ starts as a single cell. Every cell with at least $2 k_n$ samples is split in two at the median of one dimension, and the dimension changes in every level of the tree. The minimum number of samples per cell is

$$
k_n = \lceil n \, b_n \rceil, \qquad b_n = w \, n^{-l}, \qquad l \in (0, 1/3).
$$

Every cell $A$ is a product $A_1 \times A_2$ of a region of $X$ and a region of $Y$. With $P_n$ the fraction of samples in each region, the estimate is (eq. 5)

$$
\hat{I}_n = \sum_A P_n(A) \log_2 \frac{P_n(A)}{P_n(A_1 \times \mathbb{R}^q) \, P_n(\mathbb{R}^p \times A_2)}.
$$

This is `emi()`.

## 2. Prune it

A large tree fits the noise of the samples. Pruning looks for the tree with the best balance between its MI and its size (eq. 25):

$$
\hat{T} = \arg\max_{T} \; \hat{I}_n(T) - \lambda \, \phi_n(|T|).
$$

The penalty for a tree with $k$ cells in $d$ dimensions is (eqs. 15 and 23, with $\delta_n = e^{-n^{1/3}}$)

$$
\phi_n(k) = \frac{12}{b_n} \sqrt{\frac{8}{n} \left( \ln 8 + n^{1/3} - \ln b_n + k \left[ (d+1) \ln 2 + d \ln n \right] \right)},
$$

and $\phi_n(1) = 0$, since a single cell has no estimation error. For every size, the pruned tree with the highest MI is found exactly with dynamic programming (eqs. 49 and 50).

The MI of $\hat{T}$ is `plain_reg_emi()`, and the same value minus its penalty is `reg_emi()` (eq. 24). In the paper, both converge to the true MI as the number of samples grows (Theorem 3).

## Differences with the paper

- **The factor $\lambda$.** The paper has none, i.e., $\lambda = 1$. Its penalty is a worst-case bound, and in practice it is so large that it removes the whole tree: with 2000 samples it is around 380 bits for two cells. The default is $2.3 \times 10^{-5}$, chosen in practice, so the finite-sample guarantees of the paper do not apply to the estimates.
- **The position of the cut.** It is the midpoint between the two samples around the median, instead of one of them. The difference vanishes with more samples.
- **The order of the dimensions.** The paper goes through them in sequence. By default, TSP alternates those of $X$ and $Y$, see [several dimensions](../tutorials/several-dimensions.md).
