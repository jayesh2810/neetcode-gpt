import numpy as np
from typing import List


class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        # Implement RMS Normalization (similar to LayerNorm but without mean centering or beta)
        x = np.array(x)
        gamma = np.array(gamma)
        eps = 1e-5
        # Normalize x, then scale by gamma
        x_rms = np.sqrt(np.mean(x**2)+eps)
        x_norm = x/x_rms
        output = x_norm * gamma
        # Return result rounded to 4 decimal places as a list
        return np.round(output, 4)
