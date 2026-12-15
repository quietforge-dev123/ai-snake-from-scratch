import json
import math
import random

random.seed(42)


# ====================================
# 1. LOAD TRAINING DATA
# ====================================

with open("training_data_v2.json") as file:
    normal_data = json.load(file)

with open("targeted_data.json") as file:
    targeted_data = json.load(file)

with open("straight_traps.json") as file:
    straight_traps = json.load(file)

combined_data = (
    normal_data
    + targeted_data
    + straight_traps
)


# ====================================
# 2. CLEAN DATA
# ====================================

unique_data = {}
conflicts = set()

for example in combined_data:

    inputs = tuple(example[:10])
    targets = tuple(example[10:])

    if inputs in unique_data:

        if unique_data[inputs] != targets:
            conflicts.add(inputs)

    else:
        unique_data[inputs] = targets

for inputs in conflicts:
    del unique_data[inputs]


# ====================================
# 3. BALANCE DATA
# ====================================

straight_data = []
left_data = []
right_data = []

for inputs, targets in unique_data.items():

    example = (*inputs, *targets)

    if targets[0] == 1:
        straight_data.append(example)

    elif targets[1] == 1:
        left_data.append(example)

    else:
        right_data.append(example)


largest = max(
    len(straight_data),
    len(left_data),
    len(right_data)
)


def balance(examples):

    additional = largest - len(examples)

    return examples + random.choices(
        examples,
        k=additional
    )


training_data = (
    balance(straight_data)
    + balance(left_data)
    + balance(right_data)
)


print("\n--- Final Dataset ---")
print("Original examples:", len(combined_data))
print("Unique examples:", len(unique_data))
print("Conflicts:", len(conflicts))
print("Examples per movement:", largest)
print("Total training examples:", len(training_data))


# ====================================
# 4. CREATE INDIVIDUAL NEURONS
# ====================================

def create_neuron():

    return {
        "w1": random.uniform(-0.5, 0.5),
        "w2": random.uniform(-0.5, 0.5),
        "w3": random.uniform(-0.5, 0.5),
        "w4": random.uniform(-0.5, 0.5),
        "w5": random.uniform(-0.5, 0.5),
        "w6": random.uniform(-0.5, 0.5),
        "w7": random.uniform(-0.5, 0.5),
        "w8": random.uniform(-0.5, 0.5),
        "w9": random.uniform(-0.5, 0.5),
        "w10": random.uniform(-0.5, 0.5),
        "bias": 0.0
    }


straight = create_neuron()
left = create_neuron()
right = create_neuron()


# ====================================
# 5. FORWARD PROPAGATION
# ====================================

def predict(neuron, inputs):

    z = (
        inputs[0] * neuron["w1"]
        + inputs[1] * neuron["w2"]
        + inputs[2] * neuron["w3"]
        + inputs[3] * neuron["w4"]
        + inputs[4] * neuron["w5"]
        + inputs[5] * neuron["w6"]
        + inputs[6] * neuron["w7"]
        + inputs[7] * neuron["w8"]
        + inputs[8] * neuron["w9"]
        + inputs[9] * neuron["w10"]
        + neuron["bias"]
    )

    return 1 / (1 + math.exp(-z))


# ====================================
# 6. LOSS AND BACKPROPAGATION
# ====================================

learning_rate = 0.1
epochs = 100


def train_neuron(neuron, inputs, target):

    prediction = predict(neuron, inputs)

    # Prevent log(0)
    p = max(1e-12, min(1 - 1e-12, prediction))

    # Binary cross-entropy
    loss = -(
        target * math.log(p)
        + (1 - target) * math.log(1 - p)
    )

    # Backpropagation
    dz = prediction - target

    # Gradient descent
    neuron["w1"] -= learning_rate * dz * inputs[0]
    neuron["w2"] -= learning_rate * dz * inputs[1]
    neuron["w3"] -= learning_rate * dz * inputs[2]
    neuron["w4"] -= learning_rate * dz * inputs[3]
    neuron["w5"] -= learning_rate * dz * inputs[4]
    neuron["w6"] -= learning_rate * dz * inputs[5]
    neuron["w7"] -= learning_rate * dz * inputs[6]
    neuron["w8"] -= learning_rate * dz * inputs[7]
    neuron["w9"] -= learning_rate * dz * inputs[8]
    neuron["w10"] -= learning_rate * dz * inputs[9]

    neuron["bias"] -= learning_rate * dz

    return loss


# ====================================
# 7. TRAIN ALL THREE NEURONS
# ====================================

print("\n--- Training Version 2 ---")

for epoch in range(1, epochs + 1):

    random.shuffle(training_data)

    total_loss = 0

    for example in training_data:

        inputs = example[:10]

        straight_target = example[10]
        left_target = example[11]
        right_target = example[12]

        total_loss += train_neuron(
            straight, inputs, straight_target
        )

        total_loss += train_neuron(
            left, inputs, left_target
        )

        total_loss += train_neuron(
            right, inputs, right_target
        )

    average_loss = total_loss / (len(training_data) * 3)

    if epoch == 1 or epoch % 10 == 0:

        print(
            f"Epoch: {epoch:3d} | "
            f"Average Loss: {average_loss:.6f}"
        )


# ====================================
# 8. EVALUATE COMBINED NETWORK
# ====================================

correct = 0
incorrect = 0

for inputs, targets in unique_data.items():

    predictions = [
        predict(straight, inputs),
        predict(left, inputs),
        predict(right, inputs)
    ]

    decision = predictions.index(max(predictions))

    target = targets.index(1)

    if decision == target:
        correct += 1
    else:
        incorrect += 1

accuracy = correct / len(unique_data) * 100

print("\n--- Version 2 Evaluation ---")
print("Correct:", correct)
print("Incorrect:", incorrect)
print(f"Training accuracy: {accuracy:.2f}%")


# ====================================
# 9. DISPLAY LEARNED PARAMETERS
# ====================================

for name, neuron in [
    ("Straight", straight),
    ("Left", left),
    ("Right", right)
]:

    print(f"\n--- {name} Neuron ---")

    for key, value in neuron.items():
        print(f"{key}: {value:.6f}")


# ====================================
# 10. SAVE VERSION 2
# ====================================

model = {
    "straight": straight,
    "left": left,
    "right": right
}

with open("snake_model_v2.json", "w") as file:

    json.dump(model, file, indent=4)

print("\nVersion 2 saved successfully!")
