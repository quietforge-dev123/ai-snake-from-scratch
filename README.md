# AI Snake — A Neural Network Built From Scratch

**Version 2.1** · Python · 10 inputs · 3 sigmoid neurons · 33 trainable parameters

Can three neurons steer a snake? On each move, the game measures danger, food direction and open space. Three independent neurons score **straight**, **left** and **right**. The highest score controls the snake.

![Live V2.1 gameplay on a 40 by 25 board, with the snake approaching food](docs/gameplay.png)

This project makes each calculation easy to follow. Python loops, dictionaries and `math.exp` are enough to go from a sensor reading to a prediction, compute a loss and update a weight. The core model uses only the Python standard library. Pygame Community Edition draws the game.

> **Disclaimer**
>
> This educational and experimental project is provided as-is, without warranties. You are responsible for how you use or modify it. See [DISCLAIMER.md](DISCLAIMER.md).

## Run the pretrained game

Use Python 3.10 or newer with a graphical desktop. The following commands use a macOS or Linux shell.

```sh
git clone https://github.com/quietforge-dev123/ai-snake-from-scratch.git
cd ai-snake-from-scratch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python play_clean.py
```

On Windows, create the environment with `py -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. Use the same install and play commands.

**Press Space to start.** The game opens paused. Each piece of food adds one segment and one point. Food spawns on a randomly chosen free square.

| Key | Effect |
| --- | --- |
| Space | Play or pause |
| S | Advance one AI move and pause |
| ↑ / ↓ | Adjust speed from 1 to 30 moves per second |
| N or R | Start a fresh, paused game with random food |
| D | Reset to a fixed opening with food straight ahead |
| I | Reopen the inspector when connected |
| Esc | Quit |

These controls apply to `play_clean.py`. The keys control playback and setup. Every turn comes from the model.

### Optional live view with NeuronScope

NeuronScope is a separate application. If you have a trusted copy, pass the directory containing `neuronscope.py` and `NeuronScope.html`.

```sh
python play_clean.py --scope ../NeuronScope
```

This loads Python code from that directory and opens the inspector in a browser. The game sends the ten inputs and the **same three scores** it used for movement. Look for **Live**, then press **S** in the game to inspect one step at a time. Keep the local inspector URL private. Without `--scope`, the game runs independently.

## How a turn works

```mermaid
flowchart LR
    B["Board and heading"] --> D["3 danger flags"]
    B --> F["4 food flags"]
    B --> A["3 flood fill areas"]
    D --> X["10 inputs"]
    F --> X
    A --> X
    X --> S["Straight · sigmoid"]
    X --> L["Left · sigmoid"]
    X --> R["Right · sigmoid"]
    S --> M["Highest score"]
    L --> M
    R --> M
    M --> G["Move or collide"]
```

All directions are relative to the head. For example, when the snake faces north, food to the southwest sets both **food behind** and **food left** to 1.

| Input | Sensor | Value |
| ---: | --- | --- |
| 1 | Danger ahead | 1 if continuing would hit a wall or body, otherwise 0 |
| 2 | Danger left | 1 if a left turn would collide, otherwise 0 |
| 3 | Danger right | 1 if a right turn would collide, otherwise 0 |
| 4 | Food ahead | 1 if food lies in the forward half-plane |
| 5 | Food behind | 1 if food lies in the rear half-plane |
| 6 | Food left | 1 if food lies to the left of the heading |
| 7 | Food right | 1 if food lies to the right of the heading |
| 8 | Space ahead | Fraction of the board reachable after moving straight |
| 9 | Space left | Fraction reachable after turning left |
| 10 | Space right | Fraction reachable after turning right |

Food flags are zero when their condition is false. Food directly ahead, for instance, has both side flags set to zero.

### Flood fill

An open square can lead into a pocket. To measure that difference, the game starts at each candidate head position and expands through free neighbors up, down, left and right. A normal move releases the tail. Eating keeps it in place. The count excludes the candidate head and is divided by the full board area, $40 \times 25 = 1000$. A blocked direction gets zero space.

[space_detection.py](space_detection.py) uses a stack and a visited set for data generation. [play_v2_random.py](play_v2_random.py) uses bits and shifts for the same calculation during play. The three areas are **inputs**. All three directions still compete, even when a danger flag is set. There is no action mask or manual fallback.

### From 33 parameters to one decision

Each neuron $j$ owns ten weights (`w1` through `w10`, in the order above) and one `bias`. Each weight scales one input. The bias shifts the score even when the inputs are zero. Three sets of eleven give **30 weights and 3 biases**. There is no hidden layer.

The weighted sum and sigmoid for each direction are

$$
z_j = b_j + \sum_{i=1}^{10} w_{ji} x_i, \qquad
p_j = \sigma(z_j) = \frac{1}{1+e^{-z_j}}.
$$

The game selects $\arg\max_j p_j$. Scores are independent and need not sum to one. Exact ties favor the first maximum in straight, left, right order. The game applies the selected turn and checks for a collision.

## Where the weights came from

1. **Explore boards.** [generate_v2_data.py](generate_v2_data.py) lets an earlier seven-input policy explore. A separate rule-based teacher labels each position. It considers collision risk, space relative to snake length, food direction and a preference for continuing straight. If all open moves are cramped, it picks the largest area.
2. **Add difficult examples.** [targeted_data.py](targeted_data.py) builds mirrored enclosures. [straight_traps.py](straight_traps.py) supplies synthetic cases where the space straight ahead competes with a turn. Each JSON row has ten inputs followed by three one-hot targets in straight, left, right order.
3. **Fit V2.** [train_v2.py](train_v2.py) merges the three datasets, deduplicates inputs, removes conflicting labels and oversamples smaller classes. It shuffles examples and updates all three neurons per example for 100 epochs with learning rate $\eta=0.1$.
4. **Refine V2.1.** [train_v21.py](train_v21.py) starts with the V2 parameters. Only straight `w1`, left `w2` and right `w3` change. The other 30 parameters stay fixed.

### Binary cross-entropy and manual backpropagation

For one neuron with binary target $y$ and score $p$, V2 uses

$$
\mathcal{L} = -[y\log p + (1-y)\log(1-p)].
$$

The code clips the value used inside the logarithms to avoid taking the log of zero. Combining the sigmoid derivative with binary cross-entropy gives

$$
\frac{\partial \mathcal{L}}{\partial z}=p-y, \qquad
\frac{\partial \mathcal{L}}{\partial w_i}=(p-y)x_i, \qquad
\frac{\partial \mathcal{L}}{\partial b}=p-y.
$$

Gradient descent applies these derivatives directly.

$$
w_i \leftarrow w_i - \eta(p-y)x_i, \qquad
b \leftarrow b - \eta(p-y).
$$

V2.1 uses synthetic sensor combinations and compares each blocked direction with the best open direction. For the raw score gap $g=z_{\mathrm{blocked}}-\max_{j\,\mathrm{open}}z_j$, the target for $\sigma(g)$ is zero. Its loss is $\log(1+e^g)$ and its gradient is $\sigma(g)$. The script subtracts $0.1\sigma(g)$ from the matching danger weight for each pair. This comparison is confined to training.

### Model files and reproduction

Both checkpoints store plain JSON keyed by direction. The shared player initially reads `snake_model_v2.json`. The clean launcher then loads `snake_model_v21.json` before making its first prediction. Keep both files together. Playing never updates the parameters.

The checked-in data and checkpoints are ready to use. For a training experiment, use a **disposable copy** and run the following commands from its root. They overwrite both checkpoints. Run the second command in a new process so it reads the newly saved V2 model.

```sh
python train_v2.py
python train_v21.py
```

To regenerate the three datasets first, run `python generate_v2_data.py`, `python targeted_data.py` and `python straight_traps.py` in that copy. These scripts overwrite the corresponding JSON files. Some scripts run on import.

## Project map

| Files | Purpose |
| --- | --- |
| `play_clean.py`, `play_v2_random.py` | V2.1 launcher, optional inspector and shared inference code |
| `main.py`, `space_detection.py` | Board rules, original manual game and reference flood fill |
| `snake_model_v2.json`, `snake_model_v21.json` | Base and refined checkpoints |
| `snake_ai.py`, `*_neuron.json` | Earlier exploration policy and its three parameter files |
| `generate_v2_data.py`, `training_data_v2.json` | Teacher-labeled gameplay |
| `generate_traps.py`, `targeted_data.py`, `targeted_data.json` | Enclosure builder and labeled turn examples |
| `straight_traps.py`, `straight_traps.json` | Synthetic straight-versus-turn examples |
| `train_v2.py`, `train_v21.py` | Supervised training and targeted refinement |
| `requirements.txt`, `docs/gameplay.png` | Runtime dependency and game screenshot |

## Limitations

The model sees ten measurements of the current board. It has no memory, explicit path planner or guarantee of finding an escape. Different boards can produce identical inputs. Flood fill measures current connectivity, which can change as the body moves. The snake can loop, miss food or collide even when another move is open. Training accuracy measures agreement with the training labels and does not establish performance on new games.

[Dependency notices and permissions](NOTICE.md) · [Security reporting](SECURITY.md) · [Disclaimer](DISCLAIMER.md)
