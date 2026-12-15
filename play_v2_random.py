"""Run python3 play_v2_random.py or python3 play_v2_random.py --benchmark. No retraining."""
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path
from main import Game, COLS, ROWS

ROOT = Path(__file__).resolve().parent
NAMES = ("straight", "left", "right")
TURNS = (0, -1, 1)
SEEDS = range(1000, 1100)
LIMIT = 10000


def load(name):
    return json.loads((ROOT / name).read_text())


def scores(model, inputs):
    result = []
    for name in NAMES:
        neuron = model[name]
        z = sum(x * neuron[f"w{i}"] for i, x in enumerate(inputs, 1))
        result.append(1 / (1 + math.exp(-(z + neuron["bias"]))))
    return result


# A bit for each square, with one blank column to prevent row wrap.
# This speeds up the same four-neighbor flood fill as space_detection.py.
STRIDE = COLS + 1
BITS = {(x, y): 1 << (x + STRIDE * y) for x in range(COLS) for y in range(ROWS)}
BOARD = sum(BITS.values())


def spaces(game, danger):
    free = BOARD
    for cell in game.snake[:-1]:
        free &= ~BITS[cell]
    results = []
    for blocked, turn in zip(danger, TURNS):
        if blocked:
            results.append(0.0)
            continue
        head = game.destination(turn)
        allowed = free
        if head == game.food:
            allowed &= ~BITS[game.snake[-1]]
        area = BITS[head]
        while True:
            expanded = (area | (area << 1) | (area >> 1)
                        | (area << STRIDE) | (area >> STRIDE)) & allowed
            if expanded == area:
                break
            area = expanded
        results.append((area.bit_count() - 1) / (COLS * ROWS))
    return tuple(results)


MODEL = load("snake_model_v2.json")


def think(game):
    sensors = game.inputs()
    inputs = sensors + spaces(game, sensors[:3])
    predictions = scores(MODEL, inputs)
    # Every direction competes, including blocked directions.
    winner = max(range(3), key=predictions.__getitem__)
    return inputs, predictions, winner


def start(seed=None):
    random.seed(seed)
    game = Game()
    # Live games start on a uniformly random free square. Keep benchmark
    # seeds and their original first food placement for repeatable comparisons.
    if seed is None:
        game.food = random.choice([cell for cell in BITS if cell not in game.snake])
    game.status = "Playing"
    return game


def benchmark():
    results = []
    reasons = Counter()
    for seed in SEEDS:
        game = start(seed)
        seen = set()
        reason = "move limit"
        for step in range(LIMIT):
            state = (game.heading, tuple(game.snake))
            if state in seen:
                reason = "loop"
                break
            seen.add(state)
            inputs, predictions, winner = think(game)
            length = len(game.snake)
            game.step(TURNS[winner])
            if game.status == "Game over":
                reason = "trapped" if all(inputs[:3]) else "collision with an alternative"
                break
            if game.food is None:
                reason = "win"
                break
            if len(game.snake) != length:
                seen.clear()
        results.append(len(game.snake) - 3)
        reasons[reason] += 1
        if len(results) % 10 == 0:
            print(f"{len(results)}/{len(SEEDS)} games", flush=True)
    print(f"V2 | Mean {statistics.mean(results):.2f} | Median {statistics.median(results)}"
          f" | Low {min(results)} | High {max(results)}")
    print(dict(reasons))


def live():
    import pygame as pg
    from main import DIRECTIONS
    pg.init()
    screen = pg.display.set_mode((1120, 650))
    pg.display.set_caption("AI Snake   /   Version 2")
    clock = pg.time.Clock()
    white, muted = "#edf3fa", "#a7b7cb"
    colors = ("#41dfaa", "#69adff", "#ffb85a")
    red = "#ff777d"
    fonts = {s: pg.font.Font(None, s) for s in (19, 22, 26, 32)}

    def label(x, y, text, color=white, size=22, right=False):
        surface = fonts[size].render(str(text), True, color)
        screen.blit(surface, (x - surface.get_width() if right else x, y))

    def center(cell):
        return cell[0]*20+10, cell[1]*20+86

    best, speed = 0, 15
    game = start()
    inputs, values, winner = think(game)
    paused, elapsed = True, 0
    while True:
        dt = min(100, clock.tick(60))
        single = False
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                pg.quit()
                return
            if event.type != pg.KEYDOWN:
                continue
            key = event.key
            if key in (pg.K_r, pg.K_n):
                game = start()
                inputs, values, winner = think(game)
                elapsed, paused = 0, True
            elif key == pg.K_SPACE:
                paused = not paused
                elapsed = 0
            elif key == pg.K_s:
                single, paused = True, True
            elif key == pg.K_UP:
                speed = min(60, speed+5)
            elif key == pg.K_DOWN:
                speed = max(1, speed-5)
        if not paused:
            elapsed += dt
        if game.status == "Playing" and (single or elapsed >= 1000/speed):
            elapsed = 0 if single else elapsed % (1000/speed)
            game.step(TURNS[winner])
            if game.status == "Playing":
                inputs, values, winner = think(game)
        score = len(game.snake)-3
        best = max(best, score)
        screen.fill("#10151f")
        label(20, 24, "AI SNAKE   /   V2", colors[0], 32)
        label(270, 26, f"Score  {score}      Best  {best}", white, 26)
        label(780, 28, f"Random food     {speed} moves/s", muted, 22, True)
        pg.draw.rect(screen, "#17212f", (0, 76, 800, 500))
        for x in range(10,800,20):
            for y in range(86,576,20):
                pg.draw.circle(screen, "#334257", (x,y), 1)
        if game.food is not None:
            pg.draw.circle(screen, red, center(game.food), 9)
        for i, cell in enumerate(game.snake):
            x,y = center(cell)
            pg.draw.rect(screen, colors[0] if not i else "#239978",
                         (x-9,y-9,18,18), border_radius=5)
        x,y = center(game.snake[0])
        dx,dy = DIRECTIONS[game.heading]
        for k in (-4,4):
            pg.draw.circle(screen, "#112331", (x+4*dx-k*dy,y+4*dy+k*dx),2)
        pg.draw.rect(screen, "#1e2a3c", (800,0,320,650))
        label(824, 22, "Neural network", white, 32)
        label(824, 55, "3 neurons   /   33 parameters", muted)
        label(824, 96, "NEURON SCORES", muted, 19)
        for i,name in enumerate(("Straight","Left","Right")):
            y = 125+i*48
            label(824,y,name,colors[i])
            label(1096,y,f"{values[i]:.4%}",white,22,True)
            pg.draw.rect(screen, "#35465c", (824,y+23,272,7),border_radius=3)
            pg.draw.rect(screen, colors[i], (824,y+23,round(272*values[i]),7),border_radius=3)
        playing = game.status == "Playing"
        label(824,279,"NEXT MOVE" if playing else "LAST MOVE",muted,19)
        label(824,303,("Go straight","Turn left","Turn right")[winner],colors[winner],32)
        label(824,356,"INPUTS",muted,19)
        for i,name in enumerate(("Danger ahead","Danger left","Danger right",
                                 "Food ahead","Food behind","Food left","Food right")):
            label(824,381+i*21,name)
            label(1096,381+i*21,inputs[i],(red if i<3 else colors[0]) if inputs[i] else muted,22,True)
        label(824,540,"REACHABLE SQUARES",muted,19)
        for i,name in enumerate(("Ahead","Left","Right")):
            label(824,564+i*23,name)
            label(1096,564+i*23,round(inputs[7+i]*COLS*ROWS),colors[i],22,True)
        status = "Paused" if paused else "Running"
        if not playing:
            status = game.status
            if status == "Game over":
                status += "  /  " + ("No open move" if all(inputs[:3]) else "An open move was available")
        label(20,588,status,red if game.status=="Game over" else white,26)
        label(20,619,"Space  Play/pause      S  Step      R / N  New game      Up/Down  Speed      Esc  Quit",muted,19)
        pg.display.flip()


if __name__ == "__main__":
    import sys
    if "--benchmark" in sys.argv:
        benchmark()
    else:
        live()
