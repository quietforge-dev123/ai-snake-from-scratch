"""Fine-tune the three direction-specific danger weights, then play.
python3 train_v21.py               train and show diagnostics
python3 train_v21.py --play        play the saved V2.1 model
python3 train_v21.py --benchmark   compare V2 and V2.1 on 100 random starts
Requires play_v2_random.py, main.py and snake_model_v2.json next to this file.
"""
import copy
import itertools
import json
import math
import random
import sys
import play_v2_random as game

OUTPUT = game.ROOT / "snake_model_v21.json"
CASE = (1, 0, 1, 1, 0, 0, 1, 0, .447, 0)
KEYS = ("w1", "w2", "w3")


def examples():
    # Synthetic sensor combinations. A legal move can lead into a tiny pocket.
    sizes = (0, .003, .05, .2, .4, .6, .8, .99)
    for danger in itertools.product((0, 1), repeat=3):
        if sum(danger) not in (1, 2):
            continue
        choices = [(0,) if blocked else sizes for blocked in danger]
        for space in itertools.product(*choices):
            if sum(space) > 1 and max(space) != sorted(space)[1]:
                continue
            for ahead, side in itertools.product((-1, 0, 1), repeat=2):
                if ahead == side == 0:
                    continue
                food = (int(ahead > 0), int(ahead < 0), int(side < 0), int(side > 0))
                yield danger + food + space


def raw(neuron, x):
    return neuron["bias"] + sum(neuron[f"w{i}"] * value
                                for i, value in enumerate(x, 1))


def train(original):
    model = copy.deepcopy(original)
    neurons = [model[name] for name in game.NAMES]
    pairs = []
    for x in examples():
        # Only training uses these labels. Keep the old preference among open moves.
        z = [raw(neuron, x) for neuron in neurons]
        best_open = max(z[i] for i in range(3) if x[i] == 0)
        for i in range(3):
            if x[i] == 1:
                # Remove the one trainable weight, leaving the fixed part of the gap.
                fixed = z[i] - neurons[i][KEYS[i]] - best_open
                pairs.append((i, fixed))

    # Binary cross-entropy for sigmoid(blocked score - open score), target 0.
    # The gradient is the sigmoid value. All other parameters stay frozen.
    rng = random.Random(42)
    for epoch in range(1, 101):
        rng.shuffle(pairs)
        loss = 0
        for i, fixed in pairs:
            gap = fixed + neurons[i][KEYS[i]]
            loss += math.log1p(math.exp(gap))
            gradient = 1 / (1 + math.exp(-gap))
            neurons[i][KEYS[i]] -= 0.1 * gradient
        if epoch in (1, 10, 50, 100):
            print(f"Epoch {epoch:3}   Mean pair loss {loss / len(pairs):.6f}")
    return model


def report(model, label):
    values = game.scores(model, CASE)
    winner = max(range(3), key=values.__getitem__)
    print(label, "screenshot decision:", game.NAMES[winner])
    for name, p, key in zip(game.NAMES, values, KEYS):
        print(f"  {name:8}  {key} = {model[name][key]:9.5f}  score = {p:.9%}")
    errors = total = 0
    for x in examples():
        scores = game.scores(model, x)
        errors += x[max(range(3), key=scores.__getitem__)]
        total += 1
    print(f"Blocked choices on synthetic training rows: {errors}/{total}")


def compare(updated):
    # Use the live random food rule with a reproducible seed for each pair.
    from collections import Counter
    original = game.MODEL
    for label, model in (("V2", original), ("V2.1", updated)):
        game.MODEL = model
        scores = []
        endings = Counter()
        for seed in range(7000, 7100):
            board = game.start(seed)
            board.food = random.choice([c for c in game.BITS if c not in board.snake])
            seen = set()
            end = "move limit"
            for step in range(10000):
                state = (board.heading, tuple(board.snake))
                if state in seen:
                    end = "loop"
                    break
                seen.add(state)
                inputs, values, winner = game.think(board)
                length = len(board.snake)
                board.step(game.TURNS[winner])
                if board.status == "Game over":
                    end = "trapped" if all(inputs[:3]) else "open move available"
                    break
                if board.food is None:
                    end = "win"
                    break
                if len(board.snake) != length:
                    seen.clear()
            scores.append(len(board.snake) - 3)
            endings[end] += 1
            if len(scores) % 10 == 0:
                print(label, len(scores), "/ 100", flush=True)
        print(f"{label} mean {sum(scores)/len(scores):.2f}, best {max(scores)}", dict(endings))
    game.MODEL = original


if __name__ == "__main__":
    if len(sys.argv) == 1:
        report(game.MODEL, "V2")
        updated = train(game.MODEL)
        report(updated, "V2.1")
        OUTPUT.write_text(json.dumps(updated, indent=2))
        print("Saved", OUTPUT.name)
    elif sys.argv[1:] in (["--play"], ["--benchmark"]):
        if not OUTPUT.exists():
            sys.exit("Run python3 train_v21.py first.")
        updated = json.loads(OUTPUT.read_text())
        print("V2.1 weights loaded. Using the existing V2 player and its original move selection.")
        if sys.argv[1] == "--play":
            game.MODEL = updated
            game.live()
        else:
            compare(updated)
    else:
        sys.exit("Use python3 train_v21.py [--play | --benchmark]")
