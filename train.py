"""Train the network on NSL-KDD and evaluate it on unseen data."""
import numpy as np

from neural_network import NeuralNetwork
from prepare_data import load_data


def evaluate(net, X, y, name, threshold=0.5):
    attack = net.forward(X) >= threshold   # what the network says
    real = y == 1                          # what it really was

    accuracy = (attack == real).mean()
    detected = (attack & real).sum()
    missed = (~attack & real).sum()
    false_alarms = (attack & ~real).sum()

    print(f"{name}: accuracy={accuracy:.3f} detected={detected} "
          f"missed={missed} false_alarms={false_alarms}")


X_train, y_train, X_test, y_test = load_data()

# Keep 20% of the training data for validation.
# Shuffle first so both parts contain every kind of traffic.
rng = np.random.default_rng(0)
order = rng.permutation(len(X_train))
cut = int(0.8 * len(X_train))
X_val, y_val = X_train[order[cut:]], y_train[order[cut:]]
X_train, y_train = X_train[order[:cut]], y_train[order[:cut]]

net = NeuralNetwork(n_inputs=122, n_hidden=16)
net.train(X_train, y_train, epochs=200, print_every=20)

# Choose the alert threshold on validation data, not on the test set
for threshold in [0.5, 0.3, 0.2, 0.1]:
    evaluate(net, X_val, y_val, f"Validation {threshold}", threshold)

# 0.2: missing an attack costs more than checking a few false alarms
evaluate(net, X_test, y_test, "Test 0.2", threshold=0.2)