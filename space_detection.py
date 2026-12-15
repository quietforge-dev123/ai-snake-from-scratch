from main import Game, COLS, ROWS


def available_space(game, turn):

    # Immediately blocked direction
    if game.danger(turn):
        return 0

    # Simulate the next head position
    new_head = game.destination(turn)

    # Simulate the snake's body after moving
    if new_head == game.food:
        blocked = set(game.snake)
    else:
        blocked = set(game.snake[:-1])

    # Start flood fill
    visited = {new_head}
    stack = [new_head]

    while stack:

        x, y = stack.pop()

        # Four neighboring squares
        neighbors = [
            (x + 1, y),
            (x - 1, y),
            (x, y + 1),
            (x, y - 1)
        ]

        for nx, ny in neighbors:

            # Outside the game board
            if nx < 0 or nx >= COLS:
                continue

            if ny < 0 or ny >= ROWS:
                continue

            # Occupied by snake
            if (nx, ny) in blocked:
                continue

            # Already counted
            if (nx, ny) in visited:
                continue

            # Discover a new square
            visited.add((nx, ny))
            stack.append((nx, ny))

    # Exclude the simulated head itself
    return len(visited) - 1


def get_available_spaces(game):

    straight_space = available_space(game, 0)
    left_space = available_space(game, -1)
    right_space = available_space(game, 1)

    return straight_space, left_space, right_space

def get_normalized_spaces(game):

    straight, left, right = get_available_spaces(game)

    total_squares = COLS * ROWS

    normalized_straight = straight / total_squares
    normalized_left = left / total_squares
    normalized_right = right / total_squares

    return (
        normalized_straight,
        normalized_left,
        normalized_right
    )
# Test space detection

def get_all_inputs(game):

    # Original 7 inputs
    (
        danger_ahead,
        danger_left,
        danger_right,
        food_ahead,
        food_behind,
        food_left,
        food_right
    ) = game.inputs()

    # New 3 inputs
    (
        space_ahead,
        space_left,
        space_right
    ) = get_normalized_spaces(game)

    # Combine all 10 inputs
    return (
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
    )

if __name__ == "__main__":

    game = Game()

    print("\n--- Normal Environment ---")

    straight, left, right = get_available_spaces(game)

    print("Total board squares:", COLS * ROWS)
    print("Snake length:", len(game.snake))
    print("Space ahead:", straight)
    print("Space left:", left)
    print("Space right:", right)

    # Create a situation with a trap

    game.snake = [
        (1, 0),
        (1, 1),
        (0, 1),
        (0, 2)
    ]

    game.heading = 3

    print("\n--- Trapped Environment ---")

    straight, left, right = get_available_spaces(game)

    print("Snake length:", len(game.snake))
    print("Space ahead:", straight)
    print("Space left:", left)
    print("Space right:", right)
    print("\n--- Normalized Space Inputs ---")

    straight, left, right = get_normalized_spaces(game)

    print("Normalized straight:", straight)
    print("Normalized left:", left)
    print("Normalized right:", right)
    print("\n--- All 10 Neural Network Inputs ---")

    inputs = get_all_inputs(game)

    names = [
        "Danger ahead",
        "Danger left",
        "Danger right",
        "Food ahead",
        "Food behind",
        "Food left",
        "Food right",
        "Space ahead",
        "Space left",
        "Space right"
    ]

    for name, value in zip(names, inputs):
        print(f"{name}: {value}")

    print("\nTotal inputs:", len(inputs))
