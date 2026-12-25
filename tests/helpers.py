import math

import numpy as np


def gaussian(rho, n, seed=0):
    z = np.random.default_rng(seed).standard_normal((n, 2))
    return z[:, :1], rho*z[:, :1] + math.sqrt(1 - rho**2)*z[:, 1:]


def plug_in_emi(tsp, x, y):
    """Eq. (5) of the paper, counting the samples of every leaf directly instead of adding up the gains of the tree."""
    data, dim_x, n = np.hstack((x, y)), x.shape[1], len(x)
    emi, stack = 0.0, [tsp.root]
    while stack:
        node = stack.pop()
        if node.left is not None:
            stack += [node.left, node.right]
            continue
        inside = (data >= node.lowerBounds) & (data <= node.upperBounds)
        in_x, in_y = inside[:, :dim_x].all(axis=1), inside[:, dim_x:].all(axis=1)
        joint = (in_x & in_y).sum()
        assert joint >= tsp.kn  # eq. (8): critical mass of every cell
        emi += joint/n * math.log2(joint*n / (in_x.sum()*in_y.sum()))
    return emi
