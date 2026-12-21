import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        a = np.asarray(x, dtype=np.float64)
        num_layers = len(weights)
        print('layers:', num_layers)

        for i, (w, b) in enumerate(zip(weights, biases)):
            w = np.asarray(w, dtype=np.float64)
            print('w: ', w.shape)
            b = np.asarray(b, dtype=np.float64)
            print('b: ', b.shape)
            z = w.T @ a + b
            print('z: ', z.shape)
            a = np.maximum(0.0, z) if i < num_layers - 1 else z
            print('a: ', a.shape)

        return np.round(a, 5)

