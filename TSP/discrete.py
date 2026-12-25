"""
Mutual information of two discrete variables by counting their symbols, for the cases where TSP is not a good choice.
"""
import numpy as np

# Below this number of samples per possible pair of symbols, adding noise and using TSP gives a lower error
MIN_SAMPLES_PER_PAIR = 5


def _symbols(samples):
    """
    Returns the symbol index of every sample and the number of symbols; each distinct row is a symbol.
    """
    samples = np.asarray(samples)
    symbols, indices = np.unique(samples.reshape(len(samples), -1), axis=0, return_inverse=True)
    return indices.ravel(), len(symbols)


def symbols_to_count(x, y):
    """
    Returns the number of symbols of X and Y if both look discrete, with enough samples to count their pairs of symbols,
    None otherwise.
    """
    n_x, n_y = _symbols(x)[1], _symbols(y)[1]
    return (n_x, n_y) if len(x) >= MIN_SAMPLES_PER_PAIR * n_x * n_y else None


def discrete_mi(x, y):
    """
    Estimates the mutual information of two discrete variables from the frequency of every pair of symbols, with the
    Miller-Madow correction of its bias. It needs several samples per possible pair of symbols.

    Parameters
    ----------
    x : array-like
        Samples of X, of shape (n_samples,) or (n_samples, x_dim). Each distinct value, or row, is a symbol.
    y : array-like
        Samples of Y, of shape (n_samples,) or (n_samples, y_dim).

    Returns
    -------
    float
        The estimated mutual information in bits, it is never negative.

    Raises
    ------
    ValueError
        If there are no samples, or X and Y have a different number of them.
    """
    n = len(x)
    if n == 0 or n != len(y):
        raise ValueError("X and Y must have the same number of samples, and at least one.")
    (x, n_x), (y, n_y) = _symbols(x), _symbols(y)
    pairs, counts = np.unique(x * n_y + y, return_counts=True)
    counts_x, counts_y = np.bincount(x)[pairs // n_y], np.bincount(y)[pairs % n_y]
    mi = np.sum(counts / n * np.log2(counts * n / (counts_x * counts_y)))
    bias = (len(pairs) - n_x - n_y + 1) / (2 * n * np.log(2))
    return float(max(mi - bias, 0.0))
