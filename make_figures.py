"""Generate verified qualitative (Fig. 4) and failure-case figures directly from checkpoints.

Examples::

    python make_figures.py --device cuda --data-root ../dataset
    python make_figures.py --main-samples cfd:098 cracktree260:6280 crack500:IMG_2935_1297_969 deepcrack:11269-5 \\
        --failure-samples cfd:054 cracktree260:DSCN6443 crack500:20160328_153404_1_721
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    _pkg_dir = Path(__file__).resolve().parent
    _pkg_name = _pkg_dir.name if _pkg_dir.name.isidentifier() else "adcnet"
    if _pkg_dir.name.isidentifier():
        sys.path.insert(0, str(_pkg_dir.parent))
    else:
        _spec = importlib.util.spec_from_file_location(
            _pkg_name,
            _pkg_dir / "__init__.py",
            submodule_search_locations=[str(_pkg_dir)],
        )
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_pkg_name] = _mod
        _spec.loader.exec_module(_mod)
    __package__ = _pkg_name

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from skimage.morphology import skeletonize
import torch

from .data import load_pair, paired_records
from .inference import predict_native
from .metrics import image_metrics
from .tiling import InputPolicy
from .train import PACKAGE_ROOT, load_checkpoint, resolve_data_root, resolve_device, write_json


DATASET_DISPLAY = {
    "cfd": "CFD",
    "cracktree260": "CrackTree260",
    "crack500": "CRACK500",
    "deepcrack": "DeepCrack",
}

DATASET_DATA_SUBDIR = {
    "cfd": "cfd",
    "cracktree260": "CrackTree260",
    "crack500": "crack500",
    "deepcrack": "deepcrack",
}

DEFAULT_MAIN_SAMPLES = [
    "cfd:098",
    "cracktree260:6280",
    "crack500:IMG_2935_1297_969",
    "deepcrack:11269-5",
]

DEFAULT_FAILURE_SAMPLES = [
    "cfd:054",
    "cracktree260:DSCN6443",
    "crack500:20160328_153404_1_721",
]

DEFAULT_FAILURE_TITLES = {
    "cfd": "CFD: Low-Contrast Missed Branch",
    "cracktree260": "CrackTree260: Shadow Fragmentation",
    "crack500": "CRACK500: Coarse-Margin Ambiguity",
    "deepcrack": "DeepCrack: Low-Recall / Clutter",
}


def parse_sample_spec(spec):
    if ":" not in spec:
        raise argparse.ArgumentTypeError(f"Expected 'dataset:sample_id', got {spec!r}")
    dataset, sample_id = spec.split(":", 1)
    dataset = dataset.strip().lower()
    if dataset not in DATASET_DISPLAY:
        raise argparse.ArgumentTypeError(
            f"Unknown dataset {dataset!r}; expected one of {tuple(DATASET_DISPLAY)}"
        )
    sample_id = sample_id.strip()
    if not sample_id:
        raise argparse.ArgumentTypeError(f"Empty sample_id in {spec!r}")
    return dataset, sample_id


def _resolve_dataset_dir(dataset, manifest, config, data_root_override):
    if data_root_override is not None:
        base = Path(data_root_override).resolve()
        for name in (DATASET_DATA_SUBDIR[dataset], dataset, dataset.upper()):
            candidate = base / name
            if candidate.is_dir():
                return candidate
        if (base / "train").is_dir():
            return base
        raise FileNotFoundError(f"Dataset directory for {dataset!r} not found under {base}")
    raw = manifest.get("dataset_root")
    if raw and Path(raw).is_dir():
        return Path(raw)
    return resolve_data_root(config["data"]["root"])


def _maybe_dilate(mask_bool, kernel_size):
    if kernel_size <= 1:
        return mask_bool.astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.dilate(mask_bool.astype(np.uint8) * 255, kernel, iterations=1) > 0


def make_heatmap(probability):
    u8 = np.rint(np.clip(probability, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def make_contour_overlay(rgb, binary_mask, thickness=1):
    contour_img = rgb.copy()
    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8) * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(contour_img, contours, -1, (0, 255, 0), max(1, int(thickness)))
    return contour_img


def make_skeleton_overlay(rgb, binary_mask, dilate=0):
    skel = skeletonize(binary_mask.astype(bool))
    vis_skel = _maybe_dilate(skel, dilate)
    out = rgb.copy()
    out[vis_skel] = (0, 255, 255)
    return out


def make_error_overlay(rgb, pred_mask, gt_mask, dilate=0):
    """Dim background RGB and highlight TP (green), FP (red), and FN (blue)."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    tp = _maybe_dilate(pred & gt, dilate)
    fp = _maybe_dilate(pred & ~gt, dilate)
    fn = _maybe_dilate(~pred & gt, dilate)

    out = np.rint(rgb.astype(np.float32) * 0.45).astype(np.uint8)
    out[fn] = (40, 140, 255)
    out[fp] = (255, 45, 45)
    out[tp] = (0, 220, 0)
    return out


def _save_png(path, rgb_or_gray, *, is_rgb=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = cv2.cvtColor(rgb_or_gray, cv2.COLOR_RGB2BGR) if is_rgb else rgb_or_gray
    ok, encoded = cv2.imencode(".png", arr)
    if not ok:
        raise OSError(f"Failed to encode PNG: {path}")
    encoded.tofile(str(path))


def _save_sample_diagnostics(sample, out_dir, *, threshold=0.5, vis_dilate=0, cracktree_vis_dilate=0):
    ds = sample["dataset"]
    sid = sample["sample_id"]
    dilate = cracktree_vis_dilate if (ds == "cracktree260" and cracktree_vis_dilate > 1) else vis_dilate
    rgb = sample["rgb"]
    gt = sample["gt_mask"] > 0
    prob = sample["probability"]
    pred = prob >= threshold

    sample_dir = Path(out_dir) / "samples" / f"{ds}_{sid}"
    _save_png(sample_dir / "input.png", rgb, is_rgb=True)
    _save_png(sample_dir / "gt_mask.png", _maybe_dilate(gt, dilate).astype(np.uint8) * 255, is_rgb=False)
    _save_png(sample_dir / "pred_mask.png", _maybe_dilate(pred, dilate).astype(np.uint8) * 255, is_rgb=False)
    _save_png(sample_dir / "heatmap.png", make_heatmap(prob), is_rgb=True)
    _save_png(sample_dir / "contours.png", make_contour_overlay(rgb, pred, thickness=max(1, dilate // 2 or 1)), is_rgb=True)
    _save_png(sample_dir / "skeleton_overlay.png", make_skeleton_overlay(rgb, pred, dilate=dilate), is_rgb=True)
    _save_png(sample_dir / "error_overlay.png", make_error_overlay(rgb, pred, gt, dilate=dilate), is_rgb=True)


def verify_and_run_sample(
    dataset,
    sample_id,
    *,
    artifacts_dir,
    data_root_override,
    device,
    amp,
    threshold,
    strict_test_split,
    model_cache,
):
    ds_dir = Path(artifacts_dir) / dataset
    ckpt_path = ds_dir / "best_dice.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    splits_path = ds_dir / "splits.json"
    if strict_test_split:
        if not splits_path.is_file():
            raise FileNotFoundError(f"splits.json not found for strict test check: {splits_path}")
        splits = json.loads(splits_path.read_text(encoding="utf-8"))["splits"]
        if sample_id not in set(splits.get("test", [])):
            raise ValueError(
                f"Sample {dataset}:{sample_id} is NOT in the test split "
                f"(pass --no-strict-test-split to override)."
            )

    if dataset not in model_cache:
        model_cache[dataset] = load_checkpoint(ckpt_path, device)
    model, saved = model_cache[dataset]
    manifest = saved["manifest"]
    config = manifest["config"]
    use_amp = bool(config["training"].get("amp", False) if amp is None else amp) and device.type == "cuda"
    policy = InputPolicy(**config["input"])

    ds_root = _resolve_dataset_dir(dataset, manifest, config, data_root_override)
    by_id = {r.sample_id: r for r in paired_records(dataset, ds_root)}
    if sample_id not in by_id:
        raise KeyError(f"Sample ID {sample_id!r} not found under {ds_root}")
    rgb, gt_mask = load_pair(by_id[sample_id])

    probability, info = predict_native(model, rgb, policy, device, amp=use_amp)
    info.pop("seam_mask", None)
    metrics = image_metrics(probability, gt_mask, threshold=threshold)

    verified = None
    max_diff = None
    test_eval_path = ds_dir / "test_evaluation.json"
    if test_eval_path.is_file() and abs(threshold - 0.5) < 1e-6:
        test_eval = json.loads(test_eval_path.read_text(encoding="utf-8"))
        matched = next((r for r in test_eval.get("images", []) if r["sample_id"] == sample_id), None)
        if matched is not None:
            keys = ("precision", "recall", "dice", "miou", "cldice", "boundary_f1_1")
            max_diff = max(abs(metrics[k] - matched[k]) for k in keys)
            verified = bool(max_diff < 1e-3)
            if not verified:
                raise AssertionError(
                    f"Metric mismatch for {dataset}:{sample_id} vs test_evaluation.json "
                    f"(max_diff={max_diff:.6f})"
                )

    return {
        "dataset": dataset,
        "sample_id": sample_id,
        "checkpoint": str(ckpt_path.resolve()),
        "rgb": rgb,
        "gt_mask": gt_mask,
        "probability": probability,
        "metrics": metrics,
        "inference_info": info,
        "verified_against_test_json": verified,
        "max_metric_diff": max_diff,
    }


def _configure_matplotlib():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.6,
    })


def render_main_figure(samples, out_path, *, threshold=0.5, dpi=300, vis_dilate=0, cracktree_vis_dilate=0):
    """Render 4-column x 6-row qualitative figure (main_exp.png) with exact per-image metrics."""
    _configure_matplotlib()
    ncols = len(samples)
    row_labels = [
        "(1) Input",
        "(2) Ground Truth",
        "(3) Prediction",
        "(4) Probability",
        "(5) Contours",
        "(6) Skeleton",
    ]
    nrows = len(row_labels)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3.1 * ncols + 0.9, 1.95 * nrows + 1.35),
        gridspec_kw={"wspace": 0.05, "hspace": 0.06},
    )
    if ncols == 1:
        axes = axes[:, None]

    for col, sample in enumerate(samples):
        ds = sample["dataset"]
        dilate = cracktree_vis_dilate if (ds == "cracktree260" and cracktree_vis_dilate > 1) else vis_dilate
        rgb = sample["rgb"]
        gt = sample["gt_mask"] > 0
        prob = sample["probability"]
        pred = prob >= threshold

        gt_vis = np.repeat((_maybe_dilate(gt, dilate).astype(np.uint8) * 255)[..., None], 3, axis=2)
        pred_vis = np.repeat((_maybe_dilate(pred, dilate).astype(np.uint8) * 255)[..., None], 3, axis=2)
        heat_vis = make_heatmap(prob)
        contour_vis = make_contour_overlay(rgb, pred, thickness=max(1, dilate // 2 or 1))
        skel_vis = make_skeleton_overlay(rgb, pred, dilate=dilate)
        panels = [rgb, gt_vis, pred_vis, heat_vis, contour_vis, skel_vis]

        for row, img in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(
                    f"{DATASET_DISPLAY.get(ds, ds)} ({sample['sample_id']})",
                    fontsize=9.5,
                    fontweight="bold",
                    pad=5,
                )
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=8.5, fontweight="bold", labelpad=5)

        m = sample["metrics"]
        footer = (
            f"Precision: {m['precision']*100:5.2f}%   Recall: {m['recall']*100:5.2f}%\n"
            f"Dice:      {m['dice']*100:5.2f}%   mIoU:   {m['miou']*100:5.2f}%\n"
            f"clDice:    {m['cldice']*100:5.2f}%   "
            + r"$\mathrm{BF}_1$-1: "
            + f"{m['boundary_f1_1']*100:5.2f}%"
        )
        axes[-1, col].set_xlabel(footer, fontsize=7.6, labelpad=6, linespacing=1.35)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.95, bottom=0.085)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def render_failure_figure(
    samples,
    titles,
    out_path,
    *,
    threshold=0.5,
    dpi=300,
    vis_dilate=0,
    cracktree_vis_dilate=0,
):
    """Render failure-case figure (failure_cases.png) with TP/FP/FN color-coded error overlays."""
    _configure_matplotlib()
    ncols = len(samples)
    row_labels = [
        "(1) Input",
        "(2) Ground Truth",
        "(3) Probability",
        "(4) Error Overlay",
    ]
    nrows = len(row_labels)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3.55 * ncols + 0.9, 2.05 * nrows + 1.45),
        gridspec_kw={"wspace": 0.06, "hspace": 0.07},
    )
    if ncols == 1:
        axes = axes[:, None]

    for col, sample in enumerate(samples):
        ds = sample["dataset"]
        dilate = cracktree_vis_dilate if (ds == "cracktree260" and cracktree_vis_dilate > 1) else vis_dilate
        rgb = sample["rgb"]
        gt = sample["gt_mask"] > 0
        prob = sample["probability"]
        pred = prob >= threshold

        gt_vis = np.repeat((_maybe_dilate(gt, dilate).astype(np.uint8) * 255)[..., None], 3, axis=2)
        heat_vis = make_heatmap(prob)
        err_vis = make_error_overlay(rgb, pred, gt, dilate=dilate)
        panels = [rgb, gt_vis, heat_vis, err_vis]

        for row, img in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                title = titles[col] if titles and col < len(titles) else DEFAULT_FAILURE_TITLES.get(ds, ds)
                ax.set_title(f"{title}\n({sample['sample_id']})", fontsize=8.8, fontweight="bold", pad=5)
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=8.5, fontweight="bold", labelpad=5)

        m = sample["metrics"]
        footer = (
            f"Pr: {m['precision']*100:5.2f}%  Re: {m['recall']*100:5.2f}%  Dice: {m['dice']*100:5.2f}%\n"
            f"clDice: {m['cldice']*100:5.2f}%  "
            + r"$\mathrm{BF}_1$-1: " + f"{m['boundary_f1_1']*100:5.2f}%  "
            + r"$\mathrm{BF}_1$-3: " + f"{m['boundary_f1_3']*100:5.2f}%"
        )
        axes[-1, col].set_xlabel(footer, fontsize=7.6, labelpad=6, linespacing=1.35)

    legend_handles = [
        mpatches.Patch(color=(0 / 255, 220 / 255, 0 / 255), label="True Positive (TP)"),
        mpatches.Patch(color=(255 / 255, 45 / 255, 45 / 255), label="False Positive (FP)"),
        mpatches.Patch(color=(40 / 255, 140 / 255, 255 / 255), label="False Negative (FN)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.2,
        bbox_to_anchor=(0.53, 0.0),
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.91, bottom=0.13)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Render verified Fig. 4 (main_exp.png) and failure-case (failure_cases.png) figures"
    )
    parser.add_argument("--artifacts-dir", type=Path, default=PACKAGE_ROOT / "artifacts")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Optional parent directory containing dataset folders (e.g. ../dataset)")
    parser.add_argument("--output-dir", type=Path,
                        default=PACKAGE_ROOT / "artifacts" / "exp_rebuttal" / "a4_figures")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--vis-dilate", type=int, default=0,
                        help="Optional visual dilation kernel size for displayed masks/overlays (0=raw)")
    parser.add_argument("--cracktree-vis-dilate", type=int, default=0,
                        help="Optional visual dilation kernel size applied only to 1-px CrackTree260 displays")
    parser.add_argument("--main-samples", nargs="+", default=DEFAULT_MAIN_SAMPLES,
                        help="Specs as dataset:sample_id for main_exp.png")
    parser.add_argument("--failure-samples", nargs="+", default=DEFAULT_FAILURE_SAMPLES,
                        help="Specs as dataset:sample_id for failure_cases.png")
    parser.add_argument("--failure-titles", nargs="+", default=None,
                        help="Optional column titles matching --failure-samples")
    parser.add_argument("--only", choices=("all", "main", "failure"), default="all")
    parser.add_argument("--strict-test-split", action=argparse.BooleanOptionalAction, default=True,
                        help="Verify every selected sample belongs to splits['test'] and matches test_evaluation.json")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    model_cache = {}
    manifest_out = {
        "artifacts_dir": str(args.artifacts_dir.resolve()),
        "device": str(device),
        "threshold": args.threshold,
        "dpi": args.dpi,
        "vis_dilate": args.vis_dilate,
        "cracktree_vis_dilate": args.cracktree_vis_dilate,
        "strict_test_split": args.strict_test_split,
        "main_samples": [],
        "failure_samples": [],
    }

    if args.only in ("all", "main"):
        main_specs = [parse_sample_spec(s) for s in args.main_samples]
        main_results = [
            verify_and_run_sample(
                ds, sid,
                artifacts_dir=args.artifacts_dir,
                data_root_override=args.data_root,
                device=device,
                amp=args.amp,
                threshold=args.threshold,
                strict_test_split=args.strict_test_split,
                model_cache=model_cache,
            )
            for ds, sid in main_specs
        ]
        for res in main_results:
            _save_sample_diagnostics(
                res, args.output_dir,
                threshold=args.threshold,
                vis_dilate=args.vis_dilate,
                cracktree_vis_dilate=args.cracktree_vis_dilate,
            )
            manifest_out["main_samples"].append({
                "dataset": res["dataset"],
                "sample_id": res["sample_id"],
                "checkpoint": res["checkpoint"],
                "verified_against_test_json": res["verified_against_test_json"],
                "max_metric_diff": res["max_metric_diff"],
                "metrics": res["metrics"],
            })
            m = res["metrics"]
            print(f"[MAIN] {res['dataset']}:{res['sample_id']} | Dice={m['dice']*100:.2f} clDice={m['cldice']*100:.2f} BF1-1={m['boundary_f1_1']*100:.2f} verified={res['verified_against_test_json']}", flush=True)
        render_main_figure(
            main_results,
            args.output_dir / "main_exp.png",
            threshold=args.threshold,
            dpi=args.dpi,
            vis_dilate=args.vis_dilate,
            cracktree_vis_dilate=args.cracktree_vis_dilate,
        )

    if args.only in ("all", "failure"):
        fail_specs = [parse_sample_spec(s) for s in args.failure_samples]
        fail_results = [
            verify_and_run_sample(
                ds, sid,
                artifacts_dir=args.artifacts_dir,
                data_root_override=args.data_root,
                device=device,
                amp=args.amp,
                threshold=args.threshold,
                strict_test_split=args.strict_test_split,
                model_cache=model_cache,
            )
            for ds, sid in fail_specs
        ]
        titles = args.failure_titles or [DEFAULT_FAILURE_TITLES[res["dataset"]] for res in fail_results]
        for res in fail_results:
            _save_sample_diagnostics(
                res, args.output_dir,
                threshold=args.threshold,
                vis_dilate=args.vis_dilate,
                cracktree_vis_dilate=args.cracktree_vis_dilate,
            )
            manifest_out["failure_samples"].append({
                "dataset": res["dataset"],
                "sample_id": res["sample_id"],
                "checkpoint": res["checkpoint"],
                "verified_against_test_json": res["verified_against_test_json"],
                "max_metric_diff": res["max_metric_diff"],
                "metrics": res["metrics"],
            })
            m = res["metrics"]
            print(f"[FAIL] {res['dataset']}:{res['sample_id']} | Pr={m['precision']*100:.2f} Re={m['recall']*100:.2f} Dice={m['dice']*100:.2f} clDice={m['cldice']*100:.2f} BF1-1={m['boundary_f1_1']*100:.2f} verified={res['verified_against_test_json']}", flush=True)
        render_failure_figure(
            fail_results,
            titles,
            args.output_dir / "failure_cases.png",
            threshold=args.threshold,
            dpi=args.dpi,
            vis_dilate=args.vis_dilate,
            cracktree_vis_dilate=args.cracktree_vis_dilate,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "figures_manifest.json", manifest_out)
    print(f"Saved figures and manifest to: {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
