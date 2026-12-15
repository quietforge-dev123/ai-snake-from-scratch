import json

from generate_traps import create_trap
from space_detection import get_all_inputs

targeted_data = []

left_count = 0
right_count = 0

for width in range(2, 11):

    for height in range(2, 11):

        for mirror in [False, True]:

            for food_side in ["left", "right"]:

                game = create_trap(
                    width,
                    height,
                    mirror
                )

                head_x, head_y = game.snake[0]

                # Place food on either side

                if food_side == "left":
                    game.food = (head_x - 2, head_y)

                else:
                    game.food = (head_x + 2, head_y)

                # Read all 10 inputs

                inputs = get_all_inputs(game)

                space_left = inputs[8]
                space_right = inputs[9]

                # Focus on confined areas
                # smaller than 50 squares

                if min(space_left, space_right) >= 0.05:
                    continue

                # Skip equal-space situations

                if space_left == space_right:
                    continue

                # Assign preferred movement

                straight_target = 0

                if space_left > space_right:

                    left_target = 1
                    right_target = 0

                    left_count += 1

                else:

                    left_target = 0
                    right_target = 1

                    right_count += 1

                # Store labeled example

                example = (
                    *inputs,
                    straight_target,
                    left_target,
                    right_target
                )

                targeted_data.append(example)


# Save targeted dataset

with open("targeted_data.json", "w") as file:

    json.dump(targeted_data, file, indent=2)


# Display results

unique_inputs = set()

for example in targeted_data:

    unique_inputs.add(tuple(example[:10]))


print("\n--- Targeted Dataset ---")

print("Total examples:", len(targeted_data))
print("Unique inputs:", len(unique_inputs))
print("Turn left:", left_count)
print("Turn right:", right_count)

print("\n--- First 4 Examples ---")

for example in targeted_data[:4]:

    print(example)

print("\nDataset saved successfully!")
