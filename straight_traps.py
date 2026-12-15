import json

straight_traps = []

small_spaces = [
    0.000,
    0.002,
    0.005,
    0.010,
    0.020,
    0.030,
    0.040
]

large_spaces = [
    0.200,
    0.350,
    0.500,
    0.650,
    0.800,
    0.900
]


for small in small_spaces:

    for large in large_spaces:

        # Situation 1
        # Straight is confined
        # Left is spacious
        # Right is blocked

        straight_traps.append((
            0, 0, 1,
            1, 0, 0, 0,
            small, large, 0.0,
            0, 1, 0
        ))

        # Situation 2
        # Straight is confined
        # Right is spacious
        # Left is blocked

        straight_traps.append((
            0, 1, 0,
            1, 0, 0, 0,
            small, 0.0, large,
            0, 0, 1
        ))

        # Situation 3
        # Straight is spacious
        # Left is confined
        # Right is blocked

        straight_traps.append((
            0, 0, 1,
            1, 0, 0, 0,
            large, small, 0.0,
            1, 0, 0
        ))

        # Situation 4
        # Straight is spacious
        # Right is confined
        # Left is blocked

        straight_traps.append((
            0, 1, 0,
            1, 0, 0, 0,
            large, 0.0, small,
            1, 0, 0
        ))


# Save dataset

with open("straight_traps.json", "w") as file:

    json.dump(straight_traps, file)


print("\n--- Straight Trap Dataset ---")

print("Total examples:", len(straight_traps))

print(
    "Straight:",
    sum(example[10] for example in straight_traps)
)

print(
    "Left:",
    sum(example[11] for example in straight_traps)
)

print(
    "Right:",
    sum(example[12] for example in straight_traps)
)

print("\nFirst four examples:")

for example in straight_traps[:4]:
    print(example)

print("\nDataset saved successfully!")
