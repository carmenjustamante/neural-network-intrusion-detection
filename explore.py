import pandas as pd

train = pd.read_csv("data/KDDTrain+.txt", header=None)
test = pd.read_csv("data/KDDTest+.txt", header=None)

print(train.shape, test.shape)
print(train.head())
print(train[41].value_counts().head(10))   # columna 41: la etiqueta