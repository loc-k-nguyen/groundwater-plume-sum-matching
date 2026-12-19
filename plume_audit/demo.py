"""Run two synthetic cases and save the diagnostic figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .evaluation import EPSILON, THRESHOLD, decode_log10, encode_log10, evaluate_frame


def synthetic_pair() -> tuple[np.ndarray, np.ndarray]:
    """Generate an underpredicted ellipse with a subthreshold skirt."""
    rows, cols = np.indices((96, 128), dtype=float)
    radius = ((rows - 48) / 19)**2 + ((cols - 64) / 32)**2
    target = np.where(radius <= 1.0, 0.6 * np.exp(-4 * radius), 0.0)
    skirt = (radius > 1.0) & (radius <= 1.12)
    raw = 0.25 * target + 3.5e-9 * skirt
    cached = np.where(raw > 0.0, np.log10(raw + EPSILON), -22.0).astype(np.float16)
    return target, cached


def save_figure(target: np.ndarray, raw: np.ndarray, corrected: np.ndarray, result: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.05), layout="constrained")
    titles = ("Synthetic target", f"Raw prediction  |  IoU {result['raw_iou']:.3f}",
              f"Sum matched  |  IoU {result['corrected_iou']:.3f}")
    for ax, field, title in zip(axes, (target, raw, corrected), titles):
        image = ax.imshow(encode_log10(field), vmin=-12, vmax=0, cmap="viridis", interpolation="nearest")
        ax.contour(field > THRESHOLD, levels=[0.5], colors="white", linewidths=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    fig.colorbar(image, ax=axes, shrink=0.76, label="log10 concentration")
    fig.suptitle(f"Synthetic example   Δlog-SSIM {result['delta_log_ssim']:+.3f}   "
                 f"ΔIoU {result['delta_iou']:+.3f}", fontsize=13)
    fig.savefig(output, dpi=160, metadata={"Description": "Analytically generated synthetic fields."})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target, cached = synthetic_pair()
    trade_off = evaluate_frame(target, cached, cached_log_diagnostic=True)
    infeasible = evaluate_frame(target, np.full_like(cached, -22.0))
    output = {"source": "synthetic", "trade_off": trade_off, "zero_prediction": infeasible}
    report = json.dumps(output, indent=2, allow_nan=False)
    (args.output_dir / "metrics.json").write_text(report + "\n", encoding="utf-8")
    raw = decode_log10(cached)
    save_figure(target, raw, raw * trade_off["scale"], trade_off, args.output_dir / "synthetic_demo.png")
    print(f"Synthetic delta log-SSIM {trade_off['delta_log_ssim']:+.5f}, "
          f"delta IoU {trade_off['delta_iou']:+.5f}")
    print(f"Zero prediction status: {infeasible['status']}")
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
