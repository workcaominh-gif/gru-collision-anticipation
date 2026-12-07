# Two-frame features + GRU

The per-frame features of the two-frame model (image branch plus flow-and-vehicle-mask branch, 1024 numbers per frame) fed into a one-direction GRU, so the risk at a frame depends on the frames before it. Trained with the exponential anticipation loss of Chan et al. (DSA). On the official Nexar test it scores AP 0.844 / AUC 0.863 (23.6 M parameters). Full comparison: [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/).

## Demo

<!-- inline-videos -->
**Demo video** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/98e54d5b-ddc7-48c9-8188-6f0f034e63ca


[Demo video, mp4](media/demo.mp4). Left: a Nexar clip (10 s). Right: this model's saved risk over time, its warning level (yellow line, 0.100) and danger level (red line, 0.234), the annotator's alert time and the marked collision. Only saved model outputs are drawn (`demo_data/clips.json`); nothing is predicted when you render. Re-render with `python scripts/render_demo.py --out media/demo.mp4`.

| Clip | Kind | Marked | First time at or above the warning level | Peak risk |
|---|---|---|---|---|
| 00665 | collision | collision marked at 8.0 s | 0.07 s | 0.62 |
| 01333 | normal driving | no collision | 0.23 s | 0.34 |
| 00546 | collision | collision marked at 8.0 s | 0.20 s | 0.36 |

These three clips come from our held-out split of Nexar's training videos (fixed seed, not hand-picked), not from the official test. Three clips illustrate behaviour; they are not a measurement. The warning and danger levels come from the comparison site's data file (`thresholds`, computed over 1,344 clips); how they were chosen is not documented in the source files, so treat them as illustrative (unverified). Clips are Nexar's, see NOTICE.md.

## Results

Official Nexar test, 1,344 clips, half ending just before a collision. One training run per model [1][2]. This model in bold; the other rows are the models of [dashcam-collision-model-zoo](../dashcam-collision-model-zoo/), which has the full comparison and the interactive site.

| Rank | System | Params | Public mAP | Private mAP | All AP | All AUC | False alarms at 80% recall |
|---|---|---|---|---|---|---|---|
| 1 | BADAS-Open (V-JEPA 2 ViT-L), run by us | 331.6 M | 0.908 | 0.900 | 0.903 | 0.906 | 15.9% |
| 2 | ViT-S student distilled from BADAS-Open (ours) | 21.9 M | 0.893 | 0.886 | 0.891 | 0.903 | 15.2% |
| 3 | Two-frame (3rd place) + time horizons (ours) | 22.6 M | 0.878 | 0.885 | 0.882 | 0.880 | 19.6% |
| 4 | Two-frame, yes/no labels (ours) | 22.6 M | 0.855 | 0.879 | 0.868 | 0.878 | 18.5% |
| 5 | ViT-S, no teacher (ours) | 21.9 M | 0.848 | 0.855 | 0.857 | 0.867 | 23.5% |
| **6** | **Two-frame features + GRU (ours)** | **23.6 M** | **0.823** | **0.853** | **0.844** | **0.863** | **22.5%** |
| 7 | Two-frame + RiskProp (ours) | 22.6 M | 0.805 | 0.816 | 0.819 | 0.812 | 31.1% |
| 8 | X3D-S video network (ours) | 3.0 M | 0.709 | 0.809 | 0.771 | 0.775 | 41.8% |
| 9 | Naive: one frame (baseline) | 11.2 M | 0.737 | 0.750 | 0.740 | 0.770 | 40.2% |
| 10 | Time-to-collision rule | none | 0.612 | 0.604 | 0.593 | 0.591 | 100% |

Public and private mAP follow Nexar's own grouping; the 'All' columns pool every clip. Parameter counts and the false-alarm column are from [1].

Sources (paths in the private research repo these were extracted from):
1. `docs/BENCHMARK.md`, section 'Current result' (official Nexar test, 1,344 clips; one training run per model).
2. `webui/data/models.js` (the comparison site's per-model official numbers; every number for this model matches [1]).

## What worked / what failed

- The GRU reaches AP 0.844, above RiskProp (0.819) but below the same trunk with a linear head and horizon labels (0.882) or yes/no labels (0.868) [1]. In our runs the memory did not pay for itself.
- Its saved risk stays low in the demo (peaks 0.62, 0.36 and 0.34 on the three clips), so its warning level is low (0.10); compare models by AP/AUC, not raw risk.
- Nexar's 9th-place solution also used ResNet18 + GRU; this is our version, not theirs.
- False alarms at 80% recall: 22.5% [1].

## How it works

```mermaid
flowchart LR
    C[16 consecutive frames: RGB, flow, vehicle mask] --> TS[two-stream ResNet18 trunk, 1024 features per frame]
    TS --> G[GRU 1024 to 256, one direction]
    G --> H[linear 256 to 1]
    H --> R[risk at every frame]
    R --> LOSS["DSA loss: collision clip weight exp(-seconds to collision); normal clip: all frames 0"]
```

- `fcw_zoo.StreamGRU`: the two-stream trunk (`fcw_lab.TwoStream` with the head removed) gives 1024 features per frame; a one-direction GRU (hidden 256, so it can run live) and a linear head give a risk per frame. `score_array` runs a whole clip in one pass.
- Loss (`train_gru`): for a collision clip the 'yes' term of a frame is weighted by exp(-seconds to the collision), so the model is pushed hardest near the collision; normal clips are 'no' everywhere (Chan et al., ACCV 2016).
- Training windows: 16 frames ending at a random frame; batch 8 clips; AdamW 1e-3 (0.1x for the ResNet parts); 15 epochs; best validation epoch kept.

## How to train

Needs the Nexar dataset (about 25 GB of training videos) and a GPU. Features (frames at 10 fps, flow, vehicle masks) are built once by `fcw_lab.build_features` (needs `ultralytics` and a YOLOv8m-seg weight file you supply).
```python
import sys; sys.path.insert(0, "src/fcw")
import fcw_lab as L, fcw_zoo as Z, torch
parts = {p: L.load_clips(FEAT, p) for p in ("train", "val", "test")}
device = torch.device("cuda")
model, best = Z.fit("gru", Z.StreamGRU, Z.train_gru, parts, device, "work", epochs=15)
scores = Z.score_system(model, parts["test"], device)   # uses StreamGRU.score_array
```
Run in a Colab notebook originally; not re-run end to end after the copy (unverified).

## How to run

Commands below were run from a clean shell with Python 3.11 in a virtual environment that already had torch 2.15.0, numpy 2.4.6, opencv 5.1.0 and timm 1.0.31 (versions as in `requirements.txt`); nothing was downloaded for the check. Commands marked (unverified) were not run.

torchvision downloads the ResNet18 ImageNet weights (about 45 MB) on first use; the check here used the copy already in its cache.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke.py                              # model, one DSA-style step and whole-clip scoring on synthetic features
python scripts/render_demo.py --out media/demo.mp4
```


## Checkpoints

No PyTorch weights of this model were found on the machine used to prepare this repo, and none appears in the cloud-drive checkpoint listing (searched by name). See `release/CHECKPOINTS.md` and `release/DRIVE_CHECKPOINTS_WANTED.txt`.

## Data and licences

Nexar Dashcam Collision Prediction dataset (Nexar Open Data License; citation in NOTICE.md). Other third-party code and models are listed in NOTICE.md. Our code is MIT (LICENSE).

## Limitations

- One direction and 16-frame training windows; long-range memory was not tested.
- Needs vehicle masks and flow from separate tools.
- Scored at the last frame only; one seed.
- Its low warning level (0.10) is specific to its small risk values.

## Citation of work built on

- Chan, Chen, Xiang, Sun, 'Anticipating Accidents in Dashcam Videos', ACCV 2016 (DSA loss).
- Zwager, Two Frames Is All You Need: the feature extractor design.
- Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
