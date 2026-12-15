"""Seven-input policy used to explore boards for generate_v2_data.py."""
import json
import math
from pathlib import Path

folder = Path(__file__).resolve().parent

# Load all three trained neurons

with open(folder / "straight_neuron.json") as file:
    straight_model = json.load(file)

with open(folder / "left_neuron.json") as file:
    left_model = json.load(file)

with open(folder / "right_neuron.json") as file:
    right_model = json.load(file)


# Individual neuron calculation

def predict(model, inputs):

    (
        danger_ahead,
        danger_left,
        danger_right,
        food_ahead,
        food_behind,
        food_left,
        food_right
    ) = inputs

    z = (
        danger_ahead * model["w1"]
        + danger_left * model["w2"]
        + danger_right * model["w3"]
        + food_ahead * model["w4"]
        + food_behind * model["w5"]
        + food_left * model["w6"]
        + food_right * model["w7"]
        + model["bias"]
    )

    prediction = 1 / (1 + math.exp(-z))

    return prediction


# Combine all three neurons

def decide(inputs):

    straight = predict(straight_model, inputs)
    left = predict(left_model, inputs)
    right = predict(right_model, inputs)

    # Select the highest prediction

    if straight >= left and straight >= right:
        decision = 0

    elif left >= right:
        decision = -1

    else:
        decision = 1

    return decision, straight, left, right
