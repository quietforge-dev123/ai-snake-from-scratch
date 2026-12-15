import random
import json

from main import Game, COLS, ROWS
from space_detection import get_all_inputs
from snake_ai import decide

random.seed(42)

training_data = []

total_examples = 5000


# Teacher for Version 2

def teacher(inputs, snake_length):

    (
        danger_ahead,
        danger_left,
        danger_right,
        food_ahead,
        food_behind,
        food_left,
        food_right,
        space_ahead,
        space_left,
        space_right
    ) = inputs

    required_space = snake_length / (COLS * ROWS)

    # Each movement contains:
    # direction, danger, space, food

    movements = [
        (0, danger_ahead, space_ahead, food_ahead),
        (-1, danger_left, space_left, food_left),
        (1, danger_right, space_right, food_right)
    ]

    # Remove immediate collisions

    safe_moves = []

    for move in movements:

        if move[1] == 0:
            safe_moves.append(move)

    if not safe_moves:
        return None

    # Find movements with enough space

    spacious_moves = []

    for move in safe_moves:

        if move[2] >= required_space:
            spacious_moves.append(move)

    # If every direction is cramped,
    # choose the largest available area

    if not spacious_moves:

        best_move = max(
            safe_moves,
            key=lambda move: move[2]
        )

        return best_move[0]

    # Prefer food, then straight movement

    best_move = max(
        spacious_moves,
        key=lambda move: (
            move[3],
            move[0] == 0
        )
    )

    return best_move[0]


# Simulate gameplay

games_played = 0
corrections = 0

while len(training_data) < total_examples:

    game = Game()
    game.status = "Playing"

    games_played += 1

    for step in range(2000):

        if game.status != "Playing":
            break

        inputs = get_all_inputs(game)

        # Ask our improved teacher

        target = teacher(inputs, len(game.snake))

        if target is None:
            break

        # Convert answer into three targets

        straight_target = int(target == 0)
        left_target = int(target == -1)
        right_target = int(target == 1)

        example = (
            *inputs,
            straight_target,
            left_target,
            right_target
        )

        training_data.append(example)

        # Ask Version 1 for its decision

        old_inputs = inputs[:7]

        decision, _, _, _ = decide(old_inputs)

        if decision != target:
            corrections += 1

        # Let Version 1 explore the game

        game.step(decision)

        if len(training_data) % 500 == 0:
            print("Examples generated:", len(training_data))

        if len(training_data) >= total_examples:
            break


# Save dataset

with open("training_data_v2.json", "w") as file:

    json.dump(training_data, file)


print("\n--- Dataset Results ---")

print("Total examples:", len(training_data))
print("Games played:", games_played)
print("Different teacher decisions:", corrections)
print("Inputs per example:", 10)
print("Targets per example:", 3)

print("\nFirst example:", training_data[0])
print("Last example:", training_data[-1])

print("\nDataset saved successfully!")
