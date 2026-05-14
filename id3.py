import pandas as pd
from collections import Counter
import math

# Load dataset
data = pd.read_csv("placement_dataset.csv")

# Entropy Calculation
def entropy(values):
    counter = Counter(values)
    total = len(values)
    probabilities = [count / total for count in counter.values()]
    return sum([-p * math.log2(p) for p in probabilities])

# Information Gain
def information_gain(data, attribute, target):
    total_entropy = entropy(data[target])

    values = data[attribute].unique()

    weighted_entropy = 0
    for value in values:
        subset = data[data[attribute] == value]
        weighted_entropy += (len(subset) / len(data)) * entropy(subset[target])

    return total_entropy - weighted_entropy

# ID3 Algorithm
def id3(data, target, attributes):
    labels = data[target]

    # If all same class
    if len(set(labels)) == 1:
        return labels.iloc[0]

    # If no attributes left
    if not attributes:
        return Counter(labels).most_common(1)[0][0]

    # Calculate gains
    gains = [information_gain(data, attr, target) for attr in attributes]

    best_attr = attributes[gains.index(max(gains))]

    tree = {best_attr: {}}

    for value in data[best_attr].unique():
        subset = data[data[best_attr] == value]

        if subset.empty:
            tree[best_attr][value] = Counter(labels).most_common(1)[0][0]
        else:
            remaining_attrs = [attr for attr in attributes if attr != best_attr]
            tree[best_attr][value] = id3(subset, target, remaining_attrs)

    return tree

# Prediction Function
def predict(tree, sample):
    if not isinstance(tree, dict):
        return tree

    root = next(iter(tree))
    value = sample[root]

    if value in tree[root]:
        return predict(tree[root][value], sample)
    else:
        return "Not Placed"

# Build Tree
attributes = list(data.columns)
attributes.remove("Placement_Status")

decision_tree = id3(data, "Placement_Status", attributes)

print("Decision Tree:")
print(decision_tree)