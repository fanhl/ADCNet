import argparse
from dataclasses import asdict
import importlib.util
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
import numpy as np
import torch

from .data import records_from_ids, sha256
from .inference import predict_native, warmup_model
from .metrics import evaluate_records
from .tiling import InputPolicy, Stitcher
from .train import load_checkpoint, resolve_data_root, resolve_device, write_json


def _resolve_eval_root(manifest, config):
    raw = manifest.get("dataset_root")
    if raw and Path(raw).is_dir():
        return Path(raw)
    return resolve_data_root(config["data"]["root"])


def main(argv=None, default_checkpoint=None):
    parser = argparse.ArgumentParser(description="Original-size evaluation or unlabelled image inference")
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint,
                        required=default_checkpoint is None, help="Path to checkpoint (.pt)")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--image", type=Path, help="Unlabelled single image or image directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--stitching", choices=Stitcher.MODES, default="gaussian")
    parser.add_argument("--halo", type=int, default=None,
                        help="Override halo width while preserving core size (e.g. 0 for no-halo ablation)")
    parser.add_argument("--force-tiling", action="store_true",
                        help="Set full_image_pixels=0 to force tiled inference regardless of image size")
    parser.add_argument("--warmup", type=int, default=3,
                        help="Warmup forward passes before timed evaluation (0 disables)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                        help="Default: checkpoint training setting; CUDA only")
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")

    device = resolve_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    manifest = checkpoint["manifest"]
    config = manifest["config"]
    torch.set_num_threads(config["training"]["cpu_threads"])
    use_amp = bool(config["training"].get("amp", False) if args.amp is None else args.amp) and device.type == "cuda"

    policy_cfg = dict(config["input"])
    if args.halo is not None:
        base_core = policy_cfg["tile_size"] - 2 * policy_cfg["halo"]
        policy_cfg["halo"] = args.halo
        policy_cfg["tile_size"] = base_core + 2 * args.halo
    if args.force_tiling:
        policy_cfg["full_image_pixels"] = 0
    policy = InputPolicy(**policy_cfg)

    if args.image:
        paths = ([args.image] if args.image.is_file() else sorted(
            p for p in args.image.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
        ))
        if not paths:
            raise ValueError(f"No images found at: {args.image}")
        output = args.output or args.checkpoint.parent / "predictions"
        output.mkdir(parents=True, exist_ok=True)
        if args.warmup > 0:
            first_rgb = cv2.cvtColor(cv2.imread(str(paths[0])), cv2.COLOR_BGR2RGB)
            warmup_model(model, policy, device, shape=first_rgb.shape[:2], amp=use_amp, iterations=args.warmup)
        rows = []
        for path in paths:
            image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            probability, info = predict_native(model, image, policy, device, amp=use_amp, stitching=args.stitching)
            info.pop("seam_mask")
            np.save(output / f"{path.name}.probability.npy", probability)
            cv2.imwrite(str(output / f"{path.name}.mask.png"), (probability >= args.threshold).astype(np.uint8) * 255)
            rows.append({"image": str(path), **info})
        write_json(output / "summary.json", rows)
    else:
        dataset_root = _resolve_eval_root(manifest, config)
        splits = records_from_ids(config["data"]["dataset"], dataset_root, manifest["splits"])
        if any(sha256(r.mask_path) != manifest["label_sha256"][r.sample_id] for r in splits[args.split]):
            raise ValueError("Evaluation labels changed since training")
        report, rows = evaluate_records(
            model,
            splits[args.split],
            policy,
            device,
            threshold=args.threshold,
            amp=use_amp,
            stitching=args.stitching,
            warmup=args.warmup,
        )
        output = args.output or args.checkpoint.parent / f"{args.split}_evaluation.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, {
            "checkpoint": str(args.checkpoint.resolve()),
            "split": args.split,
            "threshold": args.threshold,
            "stitching": args.stitching,
            "warmup": args.warmup,
            "input_policy": asdict(policy),
            "overfit_samples": manifest["overfit_samples"],
            "metrics": report,
            "images": rows,
        })
        print(report)


if __name__ == "__main__":
    main()
