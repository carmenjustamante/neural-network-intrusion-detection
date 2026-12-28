"""Check the backpropagation gradients against numerical derivatives."""
import numpy as np
from neural_network import NeuralNetwork

EPS = 1e-5
PARAMS = ["W1", "b1", "W2", "b2"]


def loss(net, X, y):
    p = net.forward(X)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def numerical_gradient(net, name, X, y):
    """Move each weight a little and measure how much the loss changes."""
    param = getattr(net, name)
    grad = np.zeros_like(param)
    for i in np.ndindex(param.shape):
        original = param[i]
        param[i] = original + EPS
        loss_plus = loss(net, X, y)
        param[i] = original - EPS
        loss_minus = loss(net, X, y)
        param[i] = original
        grad[i] = (loss_plus - loss_minus) / (2 * EPS)
    return grad


def backprop_gradients(net, X, y):
    """One step with lr=1 subtracts exactly the gradient: before - after."""
    before = {name: getattr(net, name).copy() for name in PARAMS}
    net.backward(X, y, net.forward(X), lr=1.0)
    return {name: before[name] - getattr(net, name) for name in PARAMS}


X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)
net = NeuralNetwork(n_inputs=2, n_hidden=4)

numerical = {name: numerical_gradient(net, name, X, y) for name in PARAMS}
backprop = backprop_gradients(net, X, y)

for name in PARAMS:
    difference = np.abs(numerical[name] - backprop[name]).max()
    print(f"{name}: max difference = {difference:.1e}", "OK" if difference < 1e-7 else "WRONG")