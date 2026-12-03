# minecraftAIs

Minecraft bots that learn from a human player: record the screen and your keyboard and mouse while you play, train a convolutional network on those pairs (behaviour cloning), then let the network play by looking at the screen. The main bot chops trees; an earlier one tries PvP.

## Why it is interesting

The bot sees only pixels, like a player, and has no access to game state or mods. Most of the work went into the failure modes of imitation learning, which are written down in the code:

- **Label lag.** Inputs are recorded a few frames after the image that caused them. `train_chop_ai.py` shifts labels by `LAG_SHIFT` frames and runs an alignment diagnostic before training, because with the wrong shift no architecture learns past the label prior.
- **Mouse aim that collapses to zero.** Most frames have no camera movement, so a plain regression learns "never move". The chop model splits aim into a *is the camera moving* classifier and a direction head trained only on moving frames, and oversamples moving frames to about 40% of each batch.
- **Aim needs position.** The mouse branch uses CoordConv (an `AddCoords` layer appends x/y coordinate channels), and the input stacks 4 frames so the network sees motion.
- **Wayland.** Screen capture uses `grim`, because `mss` returns black frames under Hyprland; input goes through `evdev` `UInput`.
- **`--overfit_debug`** trains on 256 samples with no augmentation and prints per-key accuracy, move accuracy and masked mouse error every epoch: a quick check that the pipeline can learn at all before a long run.

## Pipelines

| Bot | Record | Train | Play |
|---|---|---|---|
| Tree chopping (current) | `recordDS.py` | `train_chop_ai.py` | `chopbot_run.py` |
| PvP (earlier) | `screenrec.py` | `train_bot.py` | `aiPvpPlay.py` |

`rl_finetune.py` is an experiment in fine-tuning the cloned policy with reinforcement learning (MineRL if installed, otherwise a mock environment). `play_bot.py` and `runChopper.py` are older runners kept for reference.

### Tree-chopping model

```text
4 stacked RGB frames, 180 x 320 x 12, uint8
  -> rescale, augment (zoom, brightness, contrast; training only)
  -> stem conv 16, stride 2
  ├─ keyboard branch: 4 conv blocks (24-128) -> global pool -> 5 sigmoids (w a s d left-click)
  └─ mouse branch: AddCoords -> 4 conv blocks (32-192) -> dense 128
        ├─ move: 1 sigmoid (is the camera moving?)
        └─ mouse: 2 tanh (dx, dy), loss only on moving frames
```

Recording runs at 20 FPS and saves 320 x 180 JPEG frames plus `labels.csv` (`frame, w, a, s, d, space, shift, l_click, r_click, mouse_dx, mouse_dy`). At play time `chopbot_run.py` smooths the mouse with an EMA, caps it at 40 px per frame and applies a dead zone.

## Quick start

Linux with Wayland (`grim` installed), Python 3.12, Minecraft Java Edition in a window. TensorFlow 2.22 was used for the check below.

```bash
git clone https://github.com/Vasyl-Trefilov/minecraftAIs.git
cd minecraftAIs
python3.12 -m venv .venv && . .venv/bin/activate
pip install tensorflow opencv-python numpy pandas pynput evdev

python recordDS.py                         # play and chop trees; Ctrl+C saves chop_dataset/
python train_chop_ai.py --overfit_debug    # sanity check on 256 samples
python train_chop_ai.py                    # full run, writes chopbot_v1_*.keras and mouse_clip.txt
python chopbot_run.py                      # the bot plays (needs write access to /dev/uinput)
```

The recorded dataset and the trained `.keras` files are not in the repository (they are hundreds of MB), so a fresh clone has to record its own data before `chopbot_run.py` can start. Checked on 2026-12-03 in a fresh clone: `train_chop_ai.py --overfit_debug` runs end to end and writes `chopbot_v1_last.keras`, `chopbot_v1_smart.keras` and `mouse_clip.txt` (on a synthetic 300-frame dataset, so the numbers it printed mean nothing about chopping).

`chopbotv1stable/` is a saved model from an earlier version of the chop network, kept as a reference. It loads with `tf.saved_model.load("chopbotv1stable")`: input 180 x 320 x 12 float32, outputs 5 key probabilities and 2 mouse values. It has no separate move head, so `chopbot_run.py` does not load it.

## Status and limits

- Experimental. There is no recorded success rate yet: how many trees the bot fells per minute is the number to measure next.
- The training data was one player's sessions (8,720 frames, about 7.5 minutes, for the first chop dataset), so the bot is biased toward holding left-click and walking forward.
- Linux and Wayland only as written (`grim`, `evdev`).
- Offline single-player only. Do not run it on servers whose rules forbid bots.

A rewrite in Rust on [RustingBrain](https://github.com/RustingStudio/RustingBrain), with the same pipeline and no Python, is in progress.
