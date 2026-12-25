# Reference distributions

Joint distributions with a known MI, to test the estimator. They share the same methods: `set_parameter` sets the strength of the dependence, `gen_data` draws samples, `get_ami` gives the true MI in bits, and `get_parameter` gives the parameter for a desired MI.

```{eval-rst}
.. autoclass:: TSP.distributions.AbstractDistribution
   :members:
.. autoclass:: TSP.distributions.ContinuousGaussian
.. autoclass:: TSP.distributions.ContinuousUniform
.. autoclass:: TSP.distributions.Discrete
.. autoclass:: TSP.distributions.Mixed
```
