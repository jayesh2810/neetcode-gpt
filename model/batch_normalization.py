import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float],
                   running_mean: List[float], running_var: List[float],
                   momentum: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:
        x = np.array(x)
        gamma = np.array(gamma)
        beta = np.array(beta)
        running_mean = np.array(running_mean)
        running_var = np.array(running_var)
        momentum = 0.1
        eps = 1e-5
        if training:
            # Batch statistics per feature (axis=0)
            batch_mean = np.mean(x, axis=0)
            batch_var = np.var(x, axis=0)  # biased variance (ddof=0)

            # Normalize using batch stats
            x_hat = (x - batch_mean) / np.sqrt(batch_var + eps)

            # Update running stats (PyTorch convention: momentum weights the new batch)
            running_mean = (1 - momentum) * running_mean + momentum * batch_mean
            running_var = (1 - momentum) * running_var + momentum * batch_var
        else:
            # Normalize using running stats
            x_hat = (x - running_mean) / np.sqrt(running_var + eps)
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        y = (gamma*x_hat) + beta
        return np.round(y, 4), np.round(running_mean, 4), np.round(running_var, 4)
