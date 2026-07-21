We are encountering a numerical instability issue in our reliability calculation module located at `/app/mine_rel_calc/mle.py`.

The module uses Maximum Likelihood Estimation to fit a Weibull distribution to equipment failure data. However, the optimizer fails to converge and throws an `OptimizationConvergeError` due to a poisoned gradient (NaN values) under very specific conditions. 

The bug manifests when the solver processes right-censored data where the time to failure is exactly `0.0`, and the underlying shape parameter (`beta`) is less than `1.0`. 

Your task is to:
1. Identify the source of the NaN propagation in the `_negative_gradient` function inside `/app/mine_rel_calc/mle.py`.
2. Apply a fix to correctly evaluate the gradient for these edge cases without altering the function signatures or breaking the solver's convergence for standard data. 

Note: You will need to write your own isolated test script to reproduce the `0.0` right-censored, `beta < 1.0` condition before patching the logic. Do not modify any files outside of `/app/mine_rel_calc/mle.py`.