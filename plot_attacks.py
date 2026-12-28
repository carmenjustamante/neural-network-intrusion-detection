"""Plot how many attacks of each type the network detects in the test set."""
import matplotlib.pyplot as plt
import pandas as pd

from train import X_test, net   # importing train.py trains the network first

THRESHOLD = 0.2
SEEN, NEW = "#2a78d6", "#eb6834"
INK, MUTED = "#0b0b0b", "#52514e"

train_types = pd.read_csv("data/KDDTrain+.txt", header=None)[41]
test_types = pd.read_csv("data/KDDTest+.txt", header=None)[41]
detected = pd.Series(net.forward(X_test).ravel() >= THRESHOLD)

# Detection rate for the 12 most common attack types in the test set
attacks = test_types[test_types != "normal"]
common = attacks.value_counts().head(12).index
rate = (100 * detected.groupby(test_types).mean()[common]).sort_values()
examples = train_types.value_counts().reindex(rate.index, fill_value=0)

fig, ax = plt.subplots(figsize=(9, 6), facecolor="white")
colors = [SEEN if n > 0 else NEW for n in examples]
ax.barh(rate.index, rate, color=colors, height=0.62)

for i, (value, n) in enumerate(zip(rate, examples)):
    ax.text(value + 1, i, f"{value:.0f}%", va="center", color=INK, fontweight="bold")
    ax.text(127, i, f"{n:,}", va="center", ha="right", color=MUTED)

ax.text(127, len(rate) - 0.3, "Training examples", ha="right", color=MUTED)
ax.set_xlim(0, 128)
ax.set_xticks([])
ax.tick_params(axis="y", length=0, labelcolor=INK)
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.spines["left"].set_color("#c3c2b7")
ax.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=SEEN), plt.Rectangle((0, 0), 1, 1, color=NEW)],
    labels=["Seen in training", "Never seen in training"],
    loc="upper center", bbox_to_anchor=(0.45, -0.01), ncol=2, frameon=False,
)
fig.suptitle("Attacks detected in the test set, by type", x=0.02, ha="left",
             color=INK, fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig("attacks_detected.png", dpi=160)
print("Saved attacks_detected.png")
