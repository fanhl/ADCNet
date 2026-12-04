"""Warmed-up inference latency, memory, parameter, and FLOPs benchmark for ADCNet."""
import argparse
import importlib.util
from pathlib import Path
import sys
import time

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

import numpy as np
import torch
from torch import nn

from .inference import predict_native, warmup_model
from .model import ADCNet, AdaptiveDifferenceBlock
from .tiling import InputPolicy, Stitcher, padded_shape, windows
from .train import load_checkpoint, load_config, resolve_device, write_json


DEFAULT_SHAPES = ("320x480", "384x544", "360x640", "484x648", "600x800", "720x960")


def parse_shape(text):
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid shape {text!r}; expected HxW such as 320x480")
    h, w = int(parts[0]), int(parts[1])
    if h <= 0 or w <= 0:
        raise argparse.ArgumentTypeError(f"Shape dimensions must be positive: {text!r}")
    return h, w


@torch.no_grad()
def count_forward_macs(model, height, width, device, *, amp=False, return_aux=False):
    """Count Conv2d MACs (including functional ADB differential branches) for one forward pass."""
    model.eval()
    total_macs = 0
    handles = []

    def conv_hook(module, _inputs, output):
        nonlocal total_macs
        if not isinstance(output, torch.Tensor):
            return
        b, out_c, out_h, out_w = output.shape
        k_h, k_w = module.kernel_size
        total_macs += b * out_h * out_w * out_c * (module.in_channels // module.groups) * k_h * k_w

    def adb_hook(module, _inputs, output):
        nonlocal total_macs
        if not module.enabled or not isinstance(output, torch.Tensor):
            return
        b, c, out_h, out_w = output.shape
        # Five 3x3 depthwise differential branches executed via F.conv2d.
        total_macs += 5 * b * out_h * out_w * c * 9

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, AdaptiveDifferenceBlock):
            handles.append(module.register_forward_hook(adb_hook))

    try:
        dummy_image = torch.zeros((1, 3, height, width), device=device, dtype=torch.float32)
        dummy_valid = torch.ones((1, 1, height, width), device=device, dtype=torch.float32)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            _ = model(dummy_image, dummy_valid, return_aux=return_aux)
    finally:
        for handle in handles:
            handle.remove()
    return int(total_macs)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark_aux_comparison(model, policy, shape, device, *, amp=False, warmup=5, runs=20):
    """Compare inference output parity and forward-pass latency with/without auxiliary heads."""
    h, w = padded_shape(shape) if policy.full(shape) else (policy.tile_size, policy.tile_size)
    x = torch.rand((1, 3, h, w), device=device, dtype=torch.float32)
    valid = torch.ones((1, 1, h, w), device=device, dtype=torch.float32)
    model.eval()
    with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
        out_no_aux = model(x, valid, return_aux=False)
        out_with_aux = model(x, valid, return_aux=True)
    exact_equal = bool(torch.equal(out_no_aux.mask_logits, out_with_aux.mask_logits))
    max_diff = float((out_no_aux.mask_logits - out_with_aux.mask_logits).abs().max().item())

    def measure(flag):
        for _ in range(warmup):
            with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                _ = model(x, valid, return_aux=flag)
        _sync(device)
        timings = []
        for _ in range(runs):
            _sync(device)
            t0 = time.perf_counter()
            with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                _ = model(x, valid, return_aux=flag)
            _sync(device)
            timings.append(time.perf_counter() - t0)
        return float(np.mean(timings) * 1000), float(np.median(timings) * 1000)

    no_aux_mean_ms, no_aux_med_ms = measure(False)
    with_aux_mean_ms, with_aux_med_ms = measure(True)
    return {
        "input_hw": [h, w],
        "aux_skip_exact": exact_equal,
        "max_abs_diff": max_diff,
        "without_aux_mean_ms": no_aux_mean_ms,
        "without_aux_median_ms": no_aux_med_ms,
        "with_aux_mean_ms": with_aux_mean_ms,
        "with_aux_median_ms": with_aux_med_ms,
    }


def benchmark_shapes(model, policy, device, shapes, *, amp=False, warmup=5, runs=20,
                     stitching="gaussian", compare_aux=False):
    model.eval()
    results = []
    rng = np.random.default_rng(0)
    for h, w in shapes:
        image = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        full = policy.full((h, w))
        fwd_h, fwd_w = padded_shape((h, w)) if full else (policy.tile_size, policy.tile_size)
        n_windows = 1 if full else len(windows((h, w), policy))
        macs_per_window = count_forward_macs(model, fwd_h, fwd_w, device, amp=amp, return_aux=False)
        total_gflops = 2.0 * macs_per_window * n_windows / 1e9

        warmup_model(model, policy, device, shape=(h, w), amp=amp, iterations=warmup)
        latencies = []
        peak_mb = 0.0
        for _ in range(runs):
            _, info = predict_native(model, image, policy, device, amp=amp, stitching=stitching)
            latencies.append(info["seconds"])
            peak_mb = max(peak_mb, float(info["peak_cuda_mb"]))

        arr = np.asarray(latencies, dtype=np.float64)
        mean_s = float(arr.mean())
        results.append({
            "shape": f"{h}x{w}",
            "height": h,
            "width": w,
            "mode": "full" if full else "tiled",
            "forward_hw": f"{fwd_h}x{fwd_w}",
            "windows": n_windows,
            "macs_per_window": macs_per_window,
            "total_gflops": total_gflops,
            "mean_ms": mean_s * 1000.0,
            "median_ms": float(np.median(arr) * 1000.0),
            "std_ms": float(arr.std(ddof=1) * 1000.0) if len(arr) > 1 else 0.0,
            "fps": 1.0 / mean_s if mean_s > 0 else None,
            "peak_cuda_mb": peak_mb,
        })

    aux_report = None
    if compare_aux and shapes:
        aux_report = benchmark_aux_comparison(
            model, policy, shapes[0], device, amp=amp, warmup=warmup, runs=runs
        )
    return results, aux_report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Warmed-up inference latency, memory, and FLOPs benchmark for ADCNet")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path, help="Checkpoint file (.pt)")
    group.add_argument("--config", type=Path, help="YAML config file")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                        help="Default: config setting on CUDA")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations per shape")
    parser.add_argument("--runs", type=int, default=20, help="Timed runs per shape")
    parser.add_argument("--shapes", nargs="+", type=parse_shape,
                        default=[parse_shape(s) for s in DEFAULT_SHAPES],
                        help="Image shapes as HxW (e.g. 320x480 600x800)")
    parser.add_argument("--stitching", choices=Stitcher.MODES, default="gaussian")
    parser.add_argument("--halo", type=int, default=None, help="Override halo width while preserving core size")
    parser.add_argument("--force-tiling", action="store_true", help="Force tiled inference for all shapes")
    parser.add_argument("--compare-aux", action="store_true",
                        help="Verify bit-exact parity and compare single-pass timing with/without auxiliary heads")
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.runs < 1:
        parser.error("--warmup must be >= 0 and --runs must be >= 1")

    device = resolve_device(args.device)
    if args.checkpoint is not None:
        model, saved = load_checkpoint(args.checkpoint, device)
        config = saved["manifest"]["config"]
        source_label = str(args.checkpoint.resolve())
    else:
        config = load_config(args.config)
        model = ADCNet(**config["model"]).to(device)
        source_label = str(args.config.resolve())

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

    total_params = sum(p.numel() for p in model.parameters())
    infer_params = model.inference_parameters()
    rows, aux_report = benchmark_shapes(
        model,
        policy,
        device,
        args.shapes,
        amp=use_amp,
        warmup=args.warmup,
        runs=args.runs,
        stitching=args.stitching,
        compare_aux=args.compare_aux,
    )

    print(f"ADCNet Benchmark | device={device} | amp={use_amp} | warmup={args.warmup} | runs={args.runs}")
    print(f"Parameters: total={total_params:,} | inference={infer_params:,}")
    header = f"{'Shape':<10} {'Mode':<6} {'Win':>3} {'GFLOPs':>8} {'Mean(ms)':>10} {'Med(ms)':>10} {'Std(ms)':>9} {'FPS':>8} {'VRAM(MB)':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        fps_str = f"{r['fps']:.2f}" if r["fps"] is not None else "n/a"
        print(f"{r['shape']:<10} {r['mode']:<6} {r['windows']:>3} {r['total_gflops']:>8.2f} "
              f"{r['mean_ms']:>10.2f} {r['median_ms']:>10.2f} {r['std_ms']:>9.2f} {fps_str:>8} {r['peak_cuda_mb']:>9.1f}")
    if aux_report is not None:
        print(f"Aux-head comparison ({aux_report['input_hw'][0]}x{aux_report['input_hw'][1]}): "
              f"aux_skip_exact={aux_report['aux_skip_exact']} "
              f"without_aux={aux_report['without_aux_mean_ms']:.2f}ms "
              f"with_aux={aux_report['with_aux_mean_ms']:.2f}ms")

    payload = {
        "source": source_label,
        "device": str(device),
        "amp": use_amp,
        "warmup": args.warmup,
        "runs": args.runs,
        "stitching": args.stitching,
        "total_parameters": total_params,
        "inference_parameters": infer_params,
        "results": rows,
        "aux_comparison": aux_report,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
