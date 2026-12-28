"""Turn the raw NSL-KDD files into numbers a neural network can use."""
import numpy as np
import pandas as pd

TEXT_COLUMNS = [1, 2, 3]   # protocol, service, connection flag
LABEL = 41                 # "normal" or the name of the attack
DIFFICULTY = 42            # not used: unknown for a real connection


def load_data():
    train = pd.read_csv("data/KDDTrain+.txt", header=None)
    test = pd.read_csv("data/KDDTest+.txt", header=None)

    # Answers: 1 = attack, 0 = normal
    y_train = (train[LABEL] != "normal").to_numpy(dtype=float).reshape(-1, 1)
    y_test = (test[LABEL] != "normal").to_numpy(dtype=float).reshape(-1, 1)

    # Text to columns of zeros and ones
    X_train = pd.get_dummies(train.drop(columns=[LABEL, DIFFICULTY]), columns=TEXT_COLUMNS, dtype=float)
    X_test = pd.get_dummies(test.drop(columns=[LABEL, DIFFICULTY]), columns=TEXT_COLUMNS, dtype=float)
    X_train.columns = X_train.columns.astype(str)
    X_test.columns = X_test.columns.astype(str)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

    # Shrink huge values and scale to 0-1, using only the training data
    X_train, X_test = np.log1p(X_train), np.log1p(X_test)
    maximum = X_train.max().replace(0, 1)
    X_train, X_test = X_train / maximum, X_test / maximum

    return X_train.to_numpy(), y_train, X_test.to_numpy(), y_test


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_data()
    print("Train:", X_train.shape, y_train.shape)
    print("Test: ", X_test.shape, y_test.shape)
    print("Smallest and largest value:", X_train.min(), X_train.max())
    print("Attacks in train:", y_train.mean().round(3))
    print("Attacks in test: ", y_test.mean().round(3))
