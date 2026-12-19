"""Regenerate the historical summary tables and main figure from seed data."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path(__file__).resolve().parents[1] / "results"
FAMILIES = {
    "cta_ffl_tc": "CTA-TC", "cta_ffl_konly": "CTA-K", "fno_tc": "FNO-TC",
    "pix2pix_tc": "Pix2Pix-TC", "ms_tmo_tc": "MS-TMO-TC",
}
SEED_COUNTS = {family: 9 if family == "cta_ffl_konly" else 10 for family in FAMILIES}
MULTIPLIERS = (0.8, 0.9, 1.0, 1.1, 1.2)


def read_rows(name: str) -> list[dict[str, str]]:
    with (SOURCE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(values: np.ndarray) -> dict:
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    halfwidth = float(stats.t.ppf(0.975, values.size - 1)) * sd / np.sqrt(values.size)
    p_value = float(stats.wilcoxon(values, alternative="two-sided").pvalue)
    return {
        "seeds": values.size, "mean": mean, "sd": sd, "ci_low": mean - halfwidth,
        "ci_high": mean + halfwidth, "wilcoxon_p": p_value,
    }


def holm_adjust(rows: list[dict]) -> None:
    ordered = sorted(rows, key=lambda row: row["wilcoxon_p"])
    running = 0.0
    for rank, row in enumerate(ordered):
        running = max(running, (len(rows) - rank) * row["wilcoxon_p"])
        row["holm_p"] = min(1.0, running)


def _values(rows: list[dict[str, str]], endpoint: str, family: str) -> np.ndarray:
    values = np.array([float(row[endpoint]) for row in rows])
    seed_ids = {row["seed"] for row in rows}
    if len(seed_ids) != SEED_COUNTS[family] or values.size != len(seed_ids) or not np.isfinite(values).all():
        raise ValueError(f"Expected {SEED_COUNTS[family]} unique finite seed values for {family}/{endpoint}.")
    return values


def run_replay() -> list[dict]:
    oracle = read_rows("historical_oracle_by_seed.csv")
    components = read_rows("historical_ssim_components_by_seed.csv")
    sensitivity = read_rows("historical_sensitivity_by_seed.csv")
    summaries = []
    for analysis, source, endpoints, factors in (
        ("oracle", oracle, ("delta_ssim", "delta_iou"), (1.0,)),
        ("components", components, ("d_lum_part", "d_cs_part", "d_interaction"), (1.0,)),
        ("sensitivity", sensitivity, ("delta_ssim", "delta_iou"), MULTIPLIERS),
    ):
        for endpoint in endpoints:
            tests = []
            for family, label in FAMILIES.items():
                family_rows = [row for row in source if row["family"] == family]
                for factor in factors:
                    subset = [row for row in family_rows if float(row.get("bias", 1.0)) == factor]
                    row = {
                        "analysis": analysis, "configuration": label, "endpoint": endpoint,
                        "supplied_sum_multiplier": factor, **summarize(_values(subset, endpoint, family)),
                        "unmatched_mean_log_ssim": None,
                    }
                    if analysis == "oracle" and endpoint == "delta_ssim":
                        row["unmatched_mean_log_ssim"] = float(np.mean([
                            float(item["archived_delta_ssim"]) for item in subset
                        ]))
                    tests.append(row)
            holm_adjust(tests)
            summaries.extend(tests)
    return summaries


def plot_main(rows: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.25), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.96, top=0.77, bottom=0.23, wspace=0.21)
    for ax, endpoint, title, color in zip(
        axes, ("delta_ssim", "delta_iou"), ("Matched-floor log-SSIM", "Plume-mask IoU"), ("#087E8B", "#C26522"),
    ):
        selected = [row for row in rows if row["analysis"] == "oracle" and row["endpoint"] == endpoint]
        center = np.array([row["mean"] for row in selected])
        low = np.array([row["ci_low"] for row in selected])
        high = np.array([row["ci_high"] for row in selected])
        positions = np.arange(len(selected))
        ax.axvline(0, color="#485668", ls="--", lw=1, alpha=0.7)
        ax.errorbar(center * 1000, positions, xerr=1000 * np.array([center - low, high - center]),
                    fmt="o", color=color, markersize=6, capsize=3, lw=1.8)
        ax.set_yticks(positions, [f"{row['configuration']}  (n={row['seeds']})" for row in selected])
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_xlabel("Mean corrected − raw  (×10⁻³)")
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.grid(axis="x", color="#E6EBF0")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.text(0.03, 0.92, "Oracle sum matching trades off two plume scores", fontsize=16, weight="bold")
    fig.text(0.03, 0.1, "Historical audit across 49 trained runs and 168 screened simulations.", fontsize=9)
    fig.text(0.03, 0.055, "Points show seed means. Bars are marginal 95% Student-t intervals on fixed cases.",
             fontsize=9, color="#485668")
    fig.savefig(output, dpi=180, facecolor="white",
                metadata={"Description": "Regenerated from historical aggregate seed-level summaries."})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/replay"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = run_replay()
    with (args.output_dir / "historical_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_main(rows, args.output_dir / "historical_tradeoff.png")
    print(f"Wrote {len(rows)} summaries and a figure to {args.output_dir}.")


if __name__ == "__main__":
    main()
