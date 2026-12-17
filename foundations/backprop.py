import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def backward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, y_true: float) -> Tuple[NDArray[np.float64], float]:
        # x: 1D input array
        X = np.array(x)
        # print('X: ', X)
        # w: 1D weight array
        W = np.array(w)
        # print('W: ',W)
        # b: scalar bias
        # y_true: true target value
        # Forward: z = dot(x, w) + b, y_hat = sigmoid(z)
        z = (X @ W) + b
        # print('Z: ', z)
        pred = 1/(1+np.exp(-z))
        # print('Preds: ', pred)
        # Loss: L = 0.5 * (y_hat - y_true)^2
        loss = 0.5 * (pred - y_true)**2
        # print('Loss: ', loss)
        # Return: (dL_dw rounded to 5 decimals, dL_db rounded to 5 decimals)
        delta = (pred - y_true) * (pred)*(1-pred)
        return np.round((delta*X), 5), np.round(delta, 5)
