# root-tip-detection-robot

Finds the root tips of seedlings on plate images and drives a simulated pipetting robot to each
tip to drop liquid on it.

![The simulated robot visiting each root tip found on a test plate](docs/demo.gif)

## The problem

A plant phenotyping research centre grows seedlings on square agar plates, five in a row, and
photographs them. To inoculate the roots, a pipetting robot has to put a droplet on the tip of
each primary root. This project does the whole chain on one plate image: segment the roots, find
the end of each primary root, convert it to robot coordinates, and drive the pipette there with
a controller precise enough to land within a millimetre.

I first built this for the centre in a private university project, on their images and their
robot simulator. Neither can be shared, so this repository rebuilds the same chain from new
code, on synthetic plates and with a robot simulator of my own (see
[What is not included](#what-is-not-included-and-why)).

## Approach

```mermaid
flowchart LR
    A["Plate image<br/>synth.py"] --> B["Root mask<br/>model.py, infer.py"]
    B --> C["Root tips<br/>tips.py"]
    C --> D["Robot targets<br/>coords.py"]
    D --> E["PID-driven gantry<br/>pid.py, gantry.py"]
    E --> F["Drops and errors<br/>pipeline.py, evaluate.py"]
```

**Synthetic plates** (`synth.py`). Each plate is drawn from an integer seed: a 1024 × 1024 px
image of a 120 mm dish with five seeds near the top, a primary root growing down from each as a
random walk pulled by gravity, a few lateral roots, shoots, droplets, uneven lighting and noise.
About one seedling in ten has no root. The generator also returns the root mask and the true tip
of every primary root (its lowest point), so every plate comes with exact labels. Seeds
0–9 999 are for training, 10 000–10 199 for validation and 20 000–20 049 for testing.

**Segmentation** (`model.py`, `infer.py`, `train.py`). A U-Net with an EfficientNet-B0 encoder
(segmentation-models-pytorch, one grey input channel) predicts a root probability per pixel. It
trains on 256 px patches, most of them centred on a root, mirrored left to right at random, with
binary cross-entropy plus soft Dice loss, AdamW and a cosine learning-rate decay. The epoch with
the best F1 on whole validation plates is kept. A whole plate is predicted in 256 px tiles that
overlap by 64 px, averaging the probabilities where tiles overlap, and thresholded at 0.5.

**Root tips** (`tips.py`). Each connected piece of the mask is assigned to the seedling whose
column holds its top. A seedling's pieces are thinned to a one-pixel skeleton and turned into a
graph, with small gaps (up to 15 px) bridged where the mask broke a root. In each connected part
the path runs from its top pixel down to the lowest pixel it can reach; the longest such path is
the primary root, and its end is the tip. A seedling with no mask gets no tip.

**Robot coordinates** (`coords.py`). The plate lies flat in the robot's work envelope; a pixel's
row and column scale to millimetres and shift by the plate's corner. The pipette drops from a
fixed height above the agar.

**Gantry and controller** (`gantry.py`, `pid.py`). The robot is a three-axis gantry simulated in
NumPy: each axis is a motor driven by a voltage between −24 V and +24 V, updated every 10 ms,
with static and sliding friction, a short speed lag, gravity on the vertical axis and hard
limits. One PID controller per axis drives it: proportional on the position error, derivative
on the measured speed (no kick when the goal changes), an integral that only works near the goal
and is clamped (it pushes through static friction at the end without winding up on long moves),
and a feed-forward that holds the vertical axis against gravity. The gains were chosen by
comparing six sets on 300 random goals. The pipette drops once it is within 0.5 mm of the tip
and slower than 2 mm/s; a move that hasn't settled after 10 s is reported as not reached.

**Pipeline** (`pipeline.py`). Segment, find the tips, then visit them left to right from the
home position, dropping at each. `evaluate.py` scores many plates; `demo.py` draws one.

In the private project I also trained a reinforcement-learning controller for the same task. It
reached every goal within 1 mm, but the PID was more accurate and settled about 1.5 times
faster, so this repository uses the PID.

## Results

`uv run evaluate` on the 50 test plates (seeds 20 000–20 049, never used in training or model
selection), with the committed model:

| Measure | Result |
| --- | --- |
| Plates / seedlings / seedlings with a root | 50 / 250 / 226 |
| Root mask F1 (mean per plate) | 0.997 |
| Tips found within 2 mm of the true tip | 98.7 % (223 of 226) |
| Tips found on seedlings without a root | 0 |
| Tip error, median / 90th percentile | 0.00 / 0.00 mm |
| Drop error (droplet against true tip), median / 90th percentile | 0.04 / 0.11 mm |

A pixel is 0.12 mm, so a tip error of 0.00 mm means the exact pixel. The drop error is what the
controller adds on top: well under the 1 mm the task allows. The model trained for 30 epochs
(200 steps of 16 patches each); its validation F1 reached 0.977 after 5 epochs and 0.996 at
epoch 29, the epoch kept.

![Test plate 20 000: the plate, the predicted roots with the found tips, and the pipette's path](docs/summary.png)

These numbers are on synthetic plates, which are cleaner and more regular than real photographs.
They show that the chain works end to end and how precise the controller is, not how the model
would do on real images.

## How to run

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and every dependency from
`uv.lock`. On Linux that is the CPU-only build of PyTorch, which saves several GB of GPU
libraries; to train on an NVIDIA GPU there, install a CUDA build of PyTorch instead.

```
uv sync
```

Then, from this folder:

| Command | What it does | Time on a laptop CPU |
| --- | --- | --- |
| `uv run demo` | One test plate (`--seed`, default 20000): writes `outputs/demo.gif` and `outputs/summary.png` and prints a table per seedling | under 20 s |
| `uv run evaluate` | The 50 test plates: writes `outputs/results.csv` (one row per seedling) and prints the summary above | a few minutes |
| `uv run generate` | Saves synthetic plates with their masks and tips to `data/plates/` (`--split train/val/test`, `--count`) | seconds |
| `uv run train` | Trains the model from scratch into `models/root_unet.pt` (`--epochs`, `--steps-per-epoch`, `--device`) | best on a GPU: 30 epochs took 47 minutes on a laptop GPU |
| `uv run pytest` | The tests (every module) | under a minute |
| `uv run check-public` | The publication check described below | seconds |

The demo and evaluation run offline: the model file holds its own weights, so nothing is
downloaded. Training from scratch downloads the ImageNet starting weights of the encoder once.

On macOS, if `uv run` reports `No module named 'root_tip_robot'`, macOS has marked the
environment's `.pth` files as hidden, and Python skips hidden `.pth` files. Unhide them with
`chflags nohidden .venv/lib/python3.12/site-packages/*.pth`.

## What is not included and why

- **The centre's images, labels and the model trained on them.** They belong to the research
  centre and are deliberately left out. No real plate image, mask, crop or figure made from them
  is in this repository or its history.
- **The robot simulator used in the private project.** It is not public, so the robot here runs
  on its own simulator (`gantry.py`), written from scratch with the same kind of behaviour:
  voltage-driven axes, friction, gravity and a limited work envelope.
- **A model for real plates.** The committed model was trained only on synthetic plates.

`check_public.py` guards this. Before publishing, `uv run check-public` checks every tracked
file and the full git history: only the model file and the images in `docs/` may be binary, every
image in `docs/` must be listed in the table below, no file may be larger than 15 MB, and no file,
file name or commit may contain secrets (token formats, private keys, `.env` files) or any word
from a private list of names that must stay out (kept in an untracked file). It also runs as a
test.

## Data and files

All data is synthetic, drawn by `synth.py` from integer seeds; there is no external dataset.
The plates and the figures are covered by this repository's MIT licence.

| File | Origin |
| --- | --- |
| `docs/demo.gif` | `uv run demo` (seed 20000) with `models/root_unet.pt`, copied from `outputs/` |
| `docs/summary.png` | the same run of `uv run demo` |
| `models/root_unet.pt` | `uv run train --epochs 30`, other settings at their defaults; 16-bit weights with their configuration |

Before training on the synthetic plates, the model's encoder started from the ImageNet weights
for EfficientNet-B0 that segmentation-models-pytorch provides (first published by the
EfficientNet-PyTorch project). If you reuse the model, check the terms of those starting
weights as well.

## AI use

I built this with the help of an AI coding assistant (Claude, by Anthropic). I set the goals and
made the design decisions, the assistant drafted code and text under my direction, and every
part was checked by tests, by running it and by reading the results and figures. I understand
all of the code and can explain any part of it.

## Licence

[MIT](LICENSE) © 2026 Gergely Gádor
