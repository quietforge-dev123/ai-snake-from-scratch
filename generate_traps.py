from main import Game, COLS
from space_detection import get_all_inputs


def create_trap(width, height, mirror=False):

    game = Game()

    snake = []

    # Snake extends downward from the top wall
    for y in range(height + 1):
        snake.append((width, y))

    # Snake extends toward the left wall
    for x in range(width - 1, -1, -1):
        snake.append((x, height))

    # Extra tail so the enclosure stays closed
    snake.append((0, height + 1))

    # Mirror the environment horizontally
    if mirror:
        snake = [
            (COLS - 1 - x, y)
            for x, y in snake
        ]

    game.snake = snake

    # Facing upward
    game.heading = 3

    # Food inside the small enclosure
    if mirror:
        game.food = (COLS - 1, 0)
    else:
        game.food = (0, 0)

    return game


# Test two different trapping situations

if __name__ == "__main__":

    game1 = create_trap(2, 3)

    game2 = create_trap(2, 3, mirror=True)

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

    print("\n--- Left Trap ---")

    inputs1 = get_all_inputs(game1)

    for name, value in zip(names, inputs1):
        print(f"{name}: {value}")

    print("\n--- Right Trap ---")

    inputs2 = get_all_inputs(game2)

    for name, value in zip(names, inputs2):
        print(f"{name}: {value}")
