"""AI Snake | Manual game and optional training examples."""
import csv
import random
from pathlib import Path

COLS, ROWS, CELL = 40, 25, 20
WIDTH, HEIGHT = COLS * CELL, ROWS * CELL + 100
DIRECTIONS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
FIELDS = ["danger_ahead", "danger_left", "danger_right",
          "food_ahead", "food_behind", "food_left", "food_right"]
DATA = Path(__file__).with_name("moves.csv")


class Game:
    def __init__(self):
        self.snake = [(20, 12), (19, 12), (18, 12)]
        self.heading = 0
        self.food = (28, 12)
        self.status = "Ready"

    def destination(self, turn):
        x, y = self.snake[0]
        dx, dy = DIRECTIONS[(self.heading + turn) % 4]
        return x + dx, y + dy

    def danger(self, turn):
        x, y = self.destination(turn)
        # The tail moves away on a normal step.
        return not (0 <= x < COLS and 0 <= y < ROWS) or (x, y) in self.snake[:-1]

    def inputs(self):
        x, y = self.snake[0]
        dx, dy = DIRECTIONS[self.heading]
        fx, fy = self.food[0] - x, self.food[1] - y
        forward = fx * dx + fy * dy
        right = fy * dx - fx * dy
        return (int(self.danger(0)), int(self.danger(-1)), int(self.danger(1)),
                int(forward > 0), int(forward < 0), int(right < 0), int(right > 0))

    def step(self, turn):
        if self.danger(turn):
            self.status = "Game over"
            return
        head = self.destination(turn)
        self.heading = (self.heading + turn) % 4
        self.snake.insert(0, head)
        if head != self.food:
            self.snake.pop()
            return
        occupied = set(self.snake)
        empty = [(x, y) for x in range(COLS) for y in range(ROWS)
                 if (x, y) not in occupied]
        self.food = random.choice(empty) if empty else None
        if not empty:
            self.status = "You win!"


def record(inputs, turn):
    with DATA.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(FIELDS + ["action"])
        writer.writerow([*inputs, {-1: "left", 0: "straight", 1: "right"}[turn]])


def main():
    import pygame as pg
    pg.init()
    screen = pg.display.set_mode((WIDTH, HEIGHT))
    pg.display.set_caption("AI Snake")
    clock = pg.time.Clock()
    title = pg.font.Font(None, 34)
    small = pg.font.Font(None, 23)
    keys = {pg.K_RIGHT: 0, pg.K_DOWN: 1, pg.K_LEFT: 2, pg.K_UP: 3}
    green = (93, 240, 163)
    white = (233, 242, 244)
    game = Game()
    best = elapsed = turn = 0
    recording = False
    note = "C  Record moves"

    def label(text, center, font=small, color=white):
        surface = font.render(text, True, color)
        screen.blit(surface, surface.get_rect(center=center))

    def center(point):
        return point[0] * CELL + 10, 60 + point[1] * CELL

    while True:
        dt = min(clock.tick(60), 100)
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                pg.quit()
                return
            if event.type == pg.WINDOWFOCUSLOST and game.status == "Playing":
                game.status = "Paused"
            if event.type != pg.KEYDOWN:
                continue
            key = event.key
            if key == pg.K_r:
                game = Game()
                elapsed = turn = 0
            elif key == pg.K_c:
                recording = not recording
                note = "C  Recording" if recording else "C  Record moves"
            elif key == pg.K_SPACE:
                if game.status in ("Ready", "Paused", "Playing"):
                    game.status = "Paused" if game.status == "Playing" else "Playing"
                    elapsed = 0
            elif key in keys and game.status in ("Ready", "Playing"):
                change = (keys[key] - game.heading) % 4
                if change != 2 and turn == 0:
                    turn = -1 if change == 3 else change
                    game.status = "Playing"

        if game.status == "Playing":
            elapsed += dt
            if elapsed >= 150:
                elapsed -= 150
                if recording and not game.danger(turn):
                    try:
                        record(game.inputs(), turn)
                    except OSError:
                        recording = False
                        note = "Save failed"
                game.step(turn)
                turn = 0

        score = len(game.snake) - 3
        best = max(best, score)
        screen.fill((15, 21, 29))
        label("AI SNAKE", (85, 25), title, green)
        label(f"Score  {score}       Best  {best}", (400, 25), title)
        label(note, (702, 25), small, green if recording else white)
        pg.draw.rect(screen, (24, 33, 42), (0, 50, WIDTH, HEIGHT - 100))
        for x in range(10, WIDTH, CELL):
            for y in range(60, HEIGHT - 50, CELL):
                pg.draw.circle(screen, (45, 57, 68), (x, y), 1)
        if game.food is not None:
            x, y = center(game.food)
            pg.draw.circle(screen, (255, 99, 104), (x, y), 9)
            pg.draw.circle(screen, (255, 208, 193), (x - 3, y - 3), 2)
        for i, point in enumerate(game.snake):
            x, y = center(point)
            color = green if i == 0 else (40, 188, 129)
            pg.draw.rect(screen, color, (x - 9, y - 9, 18, 18), border_radius=5)
        x, y = center(game.snake[0])
        dx, dy = DIRECTIONS[game.heading]
        for offset in (-4, 4):
            eye = (x + 4 * dx - offset * dy, y + 4 * dy + offset * dx)
            pg.draw.circle(screen, (10, 35, 31), eye, 2)
        if game.status != "Playing":
            hint = {"Ready": "Space to start", "Paused": "Space to resume",
                    "Game over": "R to restart", "You win!": "R to restart"}[game.status]
            label(f"{game.status}    /    {hint}", (400, 160), title)
        label("Arrow keys  Move         Space  Pause / resume         R  Restart         Esc  Quit", (400, 575))
        pg.display.flip()


if __name__ == "__main__":
    main()
