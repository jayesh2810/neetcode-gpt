import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        # x: 1D input array
        X = np.array(x)
        # w: 1D weight array (same length as x)
        W = np.array(w)
        # b: scalar bias
        B = b
        # activation: "sigmoid" or "relu"
        # Pre-activation: z = dot(x, w) + b
        z = (X @ W) + B
        # Sigmoid: σ(z) = 1 / (1 + exp(-z))
        sig = 1 / (1 + np.exp(-z))
        relu = max(0, z)
        if activation == 'sigmoid':
            return np.round(sig, 5)
        # ReLU: max(0, z)
        else:
            return np.float32(relu)
        # return round(your_answer, 5)
        # return np.round( relu, 5)
