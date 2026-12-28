# Neural network intrusion detection

A neural network written from scratch in Python and NumPy that detects network attacks. No machine learning libraries: the forward pass, the backpropagation and the training loop are all in [`neural_network.py`](neural_network.py).

I built it because I wanted to understand how a machine actually learns, and because I'm interested in cybersecurity, especially in how to detect attacks nobody has seen before.

## Results

The network was trained on the NSL-KDD dataset and tested on 22,544 connections it had never seen.

| | Validation | Test |
|---|---|---|
| Accuracy | 95.3% | **78.7%** |
| Attacks detected | 96.9% | **70.0%** |
| False alarms (normal traffic flagged) | 6.0% | **9.9%** |

For comparison, always answering "attack" would be right 56.9% of the time on the test set.

**Why is the test result so much lower?** The validation data comes from the same source as the training data. The test set includes 17 types of attack that do not appear in training.

![Attacks detected in the test set, by type](attacks_detected.png)

The chart shows that it is not only about having seen an attack before:

- `saint` and `mscan` are new to the network, but it detects more than 90% of them. Both scan a network for weak points, like `satan`, which it did see in training.
- `back` appeared 956 times in the training data, and the network misses all of them in the test set.

My hypothesis is that what matters is how much an attack looks like something the network already knows. I have not tested this yet.

## How it works

1. **Data.** Each connection has 41 features. Text features (protocol, service, flag) become columns of zeros and ones, and large values are reduced with a logarithm and scaled to 0-1 using only the training data. This gives 122 inputs.
2. **Network.** One hidden layer with 16 neurons and one output between 0 and 1: how sure the network is that the connection is an attack.
3. **Training.** 200 steps of gradient descent on the cross-entropy loss.
4. **Gradient check.** [`gradient_check.py`](gradient_check.py) compares the backpropagation gradients with numerical derivatives. The largest difference is around 1e-11.
5. **Alert threshold.** The network raises an alert above 0.2 instead of 0.5. On validation data, this stops 161 more attacks at a cost of about 3 false alarms each. Going down to 0.1 would cost about 14 each.

## Run it

```
pip install numpy pandas matplotlib
python download_data.py
python gradient_check.py
python train.py
python plot_attacks.py
```

`xor_example.py` is a small first example: the same network learning XOR, which a single neuron cannot do.

## Limitations

- NSL-KDD is based on simulated traffic from the late 1990s, so these results say little about modern networks.
- I had seen earlier test results before choosing the threshold on validation data, so the test score is not completely blind.
- The network looks at each connection on its own. Someone guessing passwords looks like a user who mistyped theirs, and it detects only 2% of those attacks.

## Credits

Dataset: M. Tavallaee, E. Bagheri, W. Lu and A. Ghorbani, "A Detailed Analysis of the KDD CUP 99 Data Set", 2009, downloaded from [this copy](https://github.com/defcom17/NSL_KDD).

I built this project step by step with an AI assistant as a tutor. It also wrote most of the data preparation, gradient check and plotting scripts.
