"""
Tree Structured Partition class, represents a tree (set of nodes) 
and the values associated with the MI estimation problem,
such as empirical MI, regularized MI and tree size.

Maximiliano Rojas - Information and Decision System Group - Universidad de Chile
"""

import numpy as np
import matplotlib.pyplot as plt
from TSP.tsp_node import TSPNode

class TSP:
    def __init__(self, l_bn=0.167, w_bn=5e-2, lambda_factor=2.3e-5):
        """
        Initialize the TSP instance with the necessary hyperparameters 
        for tree construction and regularization.

        Parameters
        ----------
        l_bn : float
            Exponent of the critical mass, bn = w_bn * n**(-l_bn), must lie in (0, 1/3).
        w_bn : float
            Weighting factor of the critical mass, bn = w_bn * n**(-l_bn).
        lambda_factor : float
            Regularization parameter.
        
        Raises
        ------
        ValueError
            If l_bn is not in (0, 1/3), w_bn is not positive or lambda_factor is negative.
        """
        if l_bn >= 1/3.0 or l_bn <= 0:
            raise ValueError("Parameter `l_bn` must belong to the interval (0, 1/3).")
        if not w_bn > 0:
            raise ValueError("Parameter `w_bn` must be positive.")
        if not lambda_factor >= 0:
            raise ValueError("Parameter `lambda_factor` must be non-negative.")
        
        self.l_bn = l_bn
        self.w_bn = w_bn
        self.kn = 0
        self._lambda = lambda_factor
        self.root = None
        self.dim = 0
        self.n_samples = 0
        self.tsp_size = 0
        self.tsp_reg_size = 0
        self.tsp_emi = 0.0
        self.tsp_reg_emi = 0.0
        self.tsp_plain_reg_emi = 0.0
        self.tsp_partitions = []
        self.is_regularized = False

    def grow(self, x, y):
        """
        Builds (grows) the TSP tree from data X and Y. The data arrays are combined,
        and the initial node indexes are generated to recursively partition the space.

        Parameters
        ----------
        x : array-like
            Data samples for the first variable (X). Must be 2D: shape (n_samples, x_dim).
        y : array-like
            Data samples for the second variable (Y). Must be 2D: shape (n_samples, y_dim).

        Raises
        ------
        ValueError
            If the samples have NaN or infinite values, or if a cell cannot be split because of repeated values.

        Notes
        -----
        This method updates:
            - self.root with a fully grown TSPNode tree.
            - self.tsp_emi, self.tsp_size, and self.tsp_partitions based on the grown tree.
        """
        # Convert inputs to NumPy arrays if they aren't already
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        # Concatenate X and Y into a single data array
        data = np.concatenate((x, y), axis=1)
        if not np.isfinite(data).all():
            raise ValueError("The samples must not contain NaN or infinite values.")

        # Number of samples and dimensions
        n_samples, dim = data.shape

        # Determine critical mass kn = ceil(w_bn * n^(1 - l_bn))
        kn = np.ceil(self.w_bn * (n_samples ** (1 - self.l_bn)))

        # Define the global bounds for all dimensions
        lowerBounds = np.min(data, axis=0) - 0.001
        upperBounds = np.max(data, axis=0) + 0.001

        # Create a Boolean list indicating which dims belong to X (True) and which to Y (False)
        Xdim_indicator = [True] * x.shape[1] + [False] * y.shape[1]

        # Indices of every sample in the whole space
        nodeIdx = np.arange(n_samples, dtype=int)

        # Grow the tree from the root
        root = TSPNode().grow(
            None,                   
            nodeIdx,               
            data,
            lowerBounds,
            upperBounds,
            Xdim_indicator,
            dim,
            kn,
            projDim=0
        )

        # After full growth, collect results; a failed growth leaves the previous state untouched
        self.root = root
        self.kn = kn
        self.n_samples = n_samples
        self.dim = dim
        self.is_regularized = False
        self.tsp_emi = self.root.getEMI()
        self.tsp_size = self.root.getSize()
        self.tsp_partitions = self.root.getPartitions()

    def regularize(self):
        """
        Regularizes (prunes) the grown TSP tree to balance the trade-off 
        between the empirical mutual information and model complexity.

        Raises
        ------
        RuntimeError
            If no tree (self.root) exists (i.e., grow() has not been called).

        Notes
        -----
        - Uses TSPNode.getBestEMIs to obtain the highest EMI among the pruned trees of every size.
        - The paper has no lambda_factor (i.e., it is 1), but its penalty is too large to be used in practice.
        - Updates self.tsp_reg_emi, self.tsp_plain_reg_emi and self.tsp_reg_size with the best result.
        """
        # A grown tree is required
        if self.root is None:
            raise RuntimeError("The TSP must be grown first.")

        # The size (number of leaves) of the full-grown tree
        full_tree_size = self.tsp_size

        # Penalty of every tree size, eqs. (15) and (23) of the paper with delta_n = exp(-n**(1/3)). The trivial
        # partition has no estimation error, thus its penalty is 0 (Section VII)
        n = self.n_samples
        bn = self.w_bn * n ** -self.l_bn
        sizes = np.arange(2, full_tree_size + 1)
        log_delta = np.log(8) + n ** (1/3) - np.log(bn)
        dim_log = (self.dim + 1) * np.log(2) + self.dim * np.log(n)
        penalties = np.zeros(full_tree_size)
        penalties[1:] = self._lambda * (12.0 / bn) * np.sqrt(8.0 / n * (log_delta + sizes * dim_log))

        # Penalized EMI of the best pruned tree of every size, eqs. (24) and (25)
        treesEMI = self.root.getBestEMIs()
        penalizedEMI = treesEMI - penalties
        best = np.argmax(penalizedEMI)

        # Once pruned, store the results
        self.tsp_reg_emi = penalizedEMI[best]
        self.tsp_plain_reg_emi = treesEMI[best]
        self.tsp_reg_size = int(best) + 1
        self.is_regularized = True

    def visualize(self, x, y):
        """
        Visualizes the 2D partitioning (TSP tree boundaries) over the given data.

        Parameters
        ----------
        x : array-like
            Samples for X (2D array).
        y : array-like
            Samples for Y (2D array).

        Raises
        ------
        RuntimeError
            If the tree has not been grown (self.root is None).
        ValueError
            If the data dimension is not 2.
        """
        if self.root is None:
            raise RuntimeError("The TSP must be grown first.")
        if self.dim != 2:
            raise ValueError("The tree can only be visualized for a two dimensional problem.")

        x = np.asarray(x)
        y = np.asarray(y)

        # Partitions
        partitions = self.partitions()

        # Separate partitions by type
        horizontal_partition = [p[1:] for p in partitions if p[0] == 0]
        vertical_partition   = [p[1:] for p in partitions if p[0] == 1]

        fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))

        # Left subplot: samples only
        axes[0].scatter(x, y, marker='o', edgecolor='k', s=25, alpha=0.5)
        axes[0].set_xlabel('x')
        axes[0].set_ylabel('y')
        axes[0].set_title('Samples')
        axes[0].grid(alpha=0.3)

        # Middle subplot: TSP lines over samples
        axes[1].scatter(x, y, marker='o', edgecolor='k', s=25, alpha=0.5)

        # Plot horizontal lines
        for bound in vertical_partition:
            axes[1].hlines(
                y=bound[0][1],
                xmin=bound[0][0],
                xmax=bound[1][0],
                color='black'
            )

        # Plot vertical lines
        for bound in horizontal_partition:
            axes[1].vlines(
                x=bound[0][0],
                ymin=bound[0][1],
                ymax=bound[1][1],
                color='black'
            )

        axes[1].set_xlabel('x')
        axes[1].set_ylabel('y')
        axes[1].set_title(
            f"TSP: samples={self.n_samples}, cell_samples={int(self.kn)}, grow_size={self.size()}"
        )
        axes[1].grid(alpha=0.3)

        # Right subplot: TSP lines, samples with alpha=0.1
        axes[2].scatter(x, y, marker='o', edgecolor='k', s=25, alpha=0.1)

        for bound in vertical_partition:
            axes[2].hlines(
                y=bound[0][1],
                xmin=bound[0][0],
                xmax=bound[1][0],
                color='black'
            )
        for bound in horizontal_partition:
            axes[2].vlines(
                x=bound[0][0],
                ymin=bound[0][1],
                ymax=bound[1][1],
                color='black'
            )

        axes[2].set_xlabel('x')
        axes[2].set_ylabel('y')
        axes[2].set_title("TSP Partitions")
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        plt.show()

    def emi(self):
        """
        Returns the empirical mutual information (EMI) for the fully grown TSP tree.

        Returns
        -------
        float
            The EMI value stored in `self.tsp_emi`.

        Raises
        ------
        RuntimeError
            If the tree has not been grown (self.root is None).
        """
        if self.root is None:
            raise RuntimeError("The TSP must be grown first.")
        return self.tsp_emi

    def reg_emi(self):
        """
        Returns the regularized empirical mutual information for the pruned TSP tree.

        Returns
        -------
        float
            The penalized EMI of the pruned tree, i.e., its EMI minus the complexity penalty (eq. 24 of the paper).

        Raises
        ------
        RuntimeError
            If the tree has not been regularized.
        """
        if not self.is_regularized:
            raise RuntimeError("The TSP must be regularized before obtaining the regularized EMI.")
        return self.tsp_reg_emi

    def plain_reg_emi(self):
        """
        Returns the empirical mutual information of the pruned TSP tree without subtracting the complexity penalty.

        Returns
        -------
        float
            The EMI of the pruned tree (eq. 5 of the paper).

        Raises
        ------
        RuntimeError
            If the tree has not been regularized.
        """
        if not self.is_regularized:
            raise RuntimeError("The TSP must be regularized before obtaining the regularized EMI.")
        return self.tsp_plain_reg_emi

    def size(self):
        """
        Returns the size (number of leaves) of the fully grown TSP tree.

        Returns
        -------
        int
            The tree size stored in `self.tsp_size`.

        Raises
        ------
        RuntimeError
            If the tree has not been grown (self.root is None).
        """
        if self.root is None:
            raise RuntimeError("The TSP must be grown first.")
        return self.tsp_size

    def reg_size(self):
        """
        Returns the size (number of leaves) of the pruned TSP tree 
        after the regularization process.

        Returns
        -------
        int
            The pruned tree size stored in `self.tsp_reg_size`.

        Raises
        ------
        RuntimeError
            If the tree has not been regularized.
        """
        if not self.is_regularized:
            raise RuntimeError("The TSP must be regularized before obtaining the regularized size.")
        return self.tsp_reg_size

    def partitions(self):
        """
        Returns a list of partitions in the form 
        [(dim, lower_bounds, upper_bounds), ...] for each split.

        Returns
        -------
        list
            The list of partitions stored in `self.tsp_partitions`.

        Raises
        ------
        RuntimeError
            If the tree has not been grown (self.root is None).
        """
        if self.root is None:
            raise RuntimeError("The TSP must be grown first.")
        return self.tsp_partitions
