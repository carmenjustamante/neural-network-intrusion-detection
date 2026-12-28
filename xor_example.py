import numpy as np
from neural_network import NeuralNetwork

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

net = NeuralNetwork(n_inputs=2, n_hidden=4)
net.train(X, y, epochs=10000)
print(net.forward(X).round(2))
