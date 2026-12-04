# ADCNet

Official PyTorch implementation of **ADCNet**: *Native-Resolution Crack Segmentation with Adaptive Difference Features and Connectivity-Guided Propagation*.

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Layout

Place datasets under `data/` (either inside this directory or the parent project root):

- `data/cfd/` (`train/`, `train_label/`)
- `data/CrackTree260/` (`train/`, `train_label/`)
- `data/crack500/` (`train/`, `train_label/`)
- `data/deepcrack/` (`train/`, `train_lab/`, `train.txt`, `test.txt`)

## Aligned Benchmark Seeds

| Dataset | `data.split_seed` | `training.seed` | Split Counts (Train / Val / Test) |
|---|---|---|---|
| CFD | `3408` | `3408` | 82 / 18 / 18 |
| CrackTree260 | `3407` | `3407` | 182 / 39 / 39 |
| CRACK500 | `3408` | `3408` | 1328 / 283 / 285 (scene-grouped) |
| DeepCrack | `3407` | `3407` | 261 / 29 / 237 (deduplicated) |

## Training

Run with the unified CLI (`python -m adcnet.train` or `python train.py`) or per-dataset wrappers:

```bash
python train.py --config configs/cfd.yaml --device auto
python train.py --config configs/crack500.yaml --seed 3408 --output-dir artifacts/training/crack500_s3408
```

## Evaluation & Tiling Ablations

```bash
# Standard warmed-up evaluation on the test split
python evaluate.py --checkpoint artifacts/cracktree260/best_dice.pt --split test --warmup 3

# No-halo tiling ablation (preserves 352x352 core)
python evaluate.py --checkpoint artifacts/cracktree260/best_dice.pt --halo 0 --stitching gaussian

# Alternative stitching strategies (uniform / hard)
python evaluate.py --checkpoint artifacts/cracktree260/best_dice.pt --stitching uniform
python evaluate.py --checkpoint artifacts/cracktree260/best_dice.pt --stitching hard

# Forced tiling on smaller-resolution benchmarks (e.g., DeepCrack)
python evaluate.py --checkpoint artifacts/deepcrack/best_dice.pt --force-tiling --halo 0
```

## Unlabelled Inference

```bash
python infer.py --checkpoint artifacts/cfd/best_dice.pt --input path/to/images --output results --warmup 3
```

## Architectural & Loss Ablation Configs

Pre-configured YAMLs under `configs/ablations/` cover:

- Progressive components (Table 3): `*_baseline_conv.yaml`, `*_plus_adb.yaml`, `*_plus_propagation.yaml`
- Internal ADB formulations (Table 4): `*_adb_uniform_routing.yaml`, `*_adb_unconstrained_kernels.yaml`
- Matched-supervision & propagation depth: `*_matched_sup_no_prop.yaml`, `deepcrack_prop_iter1.yaml`, `deepcrack_prop_iter3.yaml`

```bash
python train.py --config configs/ablations/crack500_matched_sup_no_prop.yaml --output-dir artifacts/ablations/crack500_matched_sup_no_prop
```

## Inference Complexity & Latency Benchmark

Measure total/inference parameter counts, GFLOPs, warmed-up latency, FPS, and peak VRAM across resolutions:

```bash
python benchmark.py --checkpoint artifacts/cfd/best_dice.pt --device auto --warmup 5 --runs 20 --compare-aux
```

## Qualitative & Failure-Case Figures

Generate verified Fig. 4 (`main_exp.png`) and color-coded TP/FP/FN failure cases (`failure_cases.png`) directly from test-split samples and `best_dice.pt` checkpoints:

```bash
python make_figures.py --device auto --data-root ../dataset
```

Pass `--cracktree-vis-dilate 3` if 1-pixel CrackTree260 lines need thicker visual rendering (raw metrics remain un-dilated).
