import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class NeuralNetwork:
    """Neural network with one hidden layer, written from scratch."""

    def __init__(self, n_inputs, n_hidden, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(size=(n_inputs, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(size=(n_hidden, 1))
        self.b2 = np.zeros(1)

    def forward(self, X):
        self.H = sigmoid(X @ self.W1 + self.b1)
        return sigmoid(self.H @ self.W2 + self.b2)

    def backward(self, X, y, p, lr):
        n = len(y)
        d2 = p - y
        d1 = (d2 @ self.W2.T) * self.H * (1 - self.H)
        self.W2 -= lr * self.H.T @ d2 / n
        self.b2 -= lr * d2.mean(axis=0)
        self.W1 -= lr * X.T @ d1 / n
        self.b1 -= lr * d1.mean(axis=0)

    def train(self, X, y, epochs, lr=0.5, print_every=2000):
        for epoch in range(epochs):
            p = self.forward(X)
            if epoch % print_every == 0:
                loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
                print(epoch, loss)
            self.backward(X, y, p, lr)