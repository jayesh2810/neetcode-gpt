import numpy as np
from typing import List


class Solution:
    def forward_and_backward(
        self,
        x: List[float],
        W1: List[List[float]],
        b1: List[float],
        W2: List[List[float]],
        b2: List[float],
        y_true: List[float],
    ) -> dict:
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        X = np.asarray(x, dtype=np.float64)
        W1 = np.asarray(W1, dtype=np.float64)
        b1 = np.asarray(b1, dtype=np.float64)
        W2 = np.asarray(W2, dtype=np.float64)
        b2 = np.asarray(b2, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=np.float64)

        hidden_pre = W1 @ X + b1
        hidden_out = np.maximum(0, hidden_pre)
        prediction = W2 @ hidden_out + b2 
        
        # Loss: MSE = mean((predictions - y_true)^2)
        loss = np.mean((prediction - y_true) ** 2)
        
        # backward
        grad_prediction  = 2 * (prediction - y_true) / len(y_true)
        grad_W2          = np.outer(grad_prediction, hidden_out)
        grad_b2          = grad_prediction
        grad_hidden_out  = W2.T @ grad_prediction
        relu_mask        = (hidden_pre > 0)
        grad_hidden_pre  = grad_hidden_out * relu_mask
        grad_W1          = np.outer(grad_hidden_pre, X)
        grad_b1          = grad_hidden_pre

        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)
        return {
            'loss': round(float(loss), 4),
            'dW1': np.round(grad_W1, 4).tolist(),
            'db1': np.round(grad_b1, 4).tolist(),
            'dW2': np.round(grad_W2, 4).tolist(),
            'db2': np.round(grad_b2, 4).tolist(),
        }
