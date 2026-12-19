"""Evaluate scalar concentration-sum correction on a single paired frame."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter
from skimage.metrics import structural_similarity

EPSILON = 1e-12
THRESHOLD = 1e-8
ROI_PADDING = 8
MIN_TARGET_PIXELS = 64
DATA_RANGE = 14.0
WINDOW_SIZE = 7


def decode_log10(cached_log: np.ndarray) -> np.ndarray:
    """Decode finite cached logs in float64 and clip concentrations at zero."""
    values = np.asarray(cached_log, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Cached prediction logs must be finite.")
    with np.errstate(over="raise", under="ignore"):
        try:
            return np.maximum(np.power(10.0, values) - EPSILON, 0.0)
        except FloatingPointError as exc:
            raise ValueError("A cached prediction log overflows float64 decoding.") from exc


def encode_log10(concentration: np.ndarray) -> np.ndarray:
    """Apply the shared log floor and return float32 for the SSIM scorer."""
    values = np.asarray(concentration, dtype=np.float64)
    return np.log10(np.maximum(values, 0.0) + EPSILON).astype(np.float32)


def _target_roi(mask: np.ndarray) -> tuple[slice, slice] | None:
    if np.count_nonzero(mask) < MIN_TARGET_PIXELS or min(mask.shape) < WINDOW_SIZE:
        return None
    rows, cols = np.nonzero(mask)
    return (
        slice(max(0, rows.min() - ROI_PADDING), min(mask.shape[0], rows.max() + ROI_PADDING + 1)),
        slice(max(0, cols.min() - ROI_PADDING), min(mask.shape[1], cols.max() + ROI_PADDING + 1)),
    )


def _mask_iou(target: np.ndarray, predicted: np.ndarray) -> float | None:
    union = np.count_nonzero(target | predicted)
    return float(np.count_nonzero(target & predicted) / union) if union else None


def _score(target_log: np.ndarray, prediction_log: np.ndarray) -> float:
    return float(structural_similarity(
        target_log, prediction_log, win_size=WINDOW_SIZE, data_range=DATA_RANGE,
        gaussian_weights=False, use_sample_covariance=True, K1=0.01, K2=0.03,
    ))


def _ssim_factors(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = x.astype(np.float64), y.astype(np.float64)
    mean_x, mean_y = uniform_filter(x, WINDOW_SIZE), uniform_filter(y, WINDOW_SIZE)
    covariance_factor = WINDOW_SIZE**2 / (WINDOW_SIZE**2 - 1)
    variance_x = covariance_factor * (uniform_filter(x * x, WINDOW_SIZE) - mean_x**2)
    variance_y = covariance_factor * (uniform_filter(y * y, WINDOW_SIZE) - mean_y**2)
    covariance = covariance_factor * (uniform_filter(x * y, WINDOW_SIZE) - mean_x * mean_y)
    c1, c2 = (0.01 * DATA_RANGE)**2, (0.03 * DATA_RANGE)**2
    luminance = (2 * mean_x * mean_y + c1) / (mean_x**2 + mean_y**2 + c1)
    contrast_structure = (2 * covariance + c2) / (variance_x + variance_y + c2)
    border = WINDOW_SIZE // 2
    return luminance[border:-border, border:-border], contrast_structure[border:-border, border:-border]


def _ssim_components(
    target_log: np.ndarray, raw_log: np.ndarray, corrected_log: np.ndarray,
) -> dict[str, float]:
    raw_luminance, raw_contrast_structure = _ssim_factors(raw_log, target_log)
    corrected_luminance, corrected_contrast_structure = _ssim_factors(corrected_log, target_log)
    change_luminance = corrected_luminance - raw_luminance
    change_contrast_structure = corrected_contrast_structure - raw_contrast_structure
    return {
        "luminance": float(np.mean(change_luminance * raw_contrast_structure)),
        "contrast_structure": float(np.mean(raw_luminance * change_contrast_structure)),
        "interaction": float(np.mean(change_luminance * change_contrast_structure)),
    }


def evaluate_frame(
    target: np.ndarray,
    cached_log: np.ndarray,
    *,
    supplied_sum: float | None = None,
    cached_log_diagnostic: bool = False,
) -> dict:
    """Return neutral, JSON-ready diagnostics for one concentration frame.

    The default uses the clipped target sum as an oracle. Pass a separately
    obtained total with supplied_sum to evaluate it against the same target.
    Missing scores and undefined corrections are represented by None.
    """
    target = np.asarray(target, dtype=np.float64)
    cached_log = np.asarray(cached_log)
    if target.ndim != 2 or not target.size or target.shape != cached_log.shape:
        raise ValueError("Expected a pair of nonempty two-dimensional arrays of equal shape.")
    if not np.isfinite(target).all():
        raise ValueError("Target concentrations must be finite.")
    target = np.maximum(target, 0.0)
    raw = decode_log10(cached_log)
    with np.errstate(over="ignore"):
        target_sum, raw_sum = float(target.sum()), float(raw.sum())
    requested = target_sum if supplied_sum is None else float(supplied_sum)
    if not np.isfinite([target_sum, raw_sum, requested]).all() or requested < 0.0:
        raise ValueError("Concentration sums must be finite and the supplied sum nonnegative.")

    target_mask, raw_mask = target > THRESHOLD, raw > THRESHOLD
    roi = _target_roi(target_mask)
    raw_iou = _mask_iou(target_mask, raw_mask)
    raw_ssim = None
    if roi is not None:
        target_log, raw_log = encode_log10(target[roi]), encode_log10(raw[roi])
        raw_ssim = _score(target_log, raw_log)

    result = {
        "status": "ok",
        "target_sum": target_sum,
        "supplied_sum": requested,
        "supplied_sum_source": "target_oracle" if supplied_sum is None else "external",
        "raw_sum": raw_sum,
        "corrected_sum": None,
        "scale": None,
        "target_mask_pixels": int(np.count_nonzero(target_mask)),
        "raw_log_ssim": raw_ssim,
        "corrected_log_ssim": None,
        "delta_log_ssim": None,
        "raw_iou": raw_iou,
        "corrected_iou": None,
        "delta_iou": None,
        "threshold_crossings": None,
        "log_ssim_components": None,
    }
    if cached_log_diagnostic:
        result["raw_cached_log_ssim_diagnostic"] = None
        if roi is not None:
            with np.errstate(over="ignore"):
                cached_crop = cached_log[roi].astype(np.float32)
            if not np.isfinite(cached_crop).all():
                raise ValueError("The cached-log diagnostic requires values representable in float32.")
            result["raw_cached_log_ssim_diagnostic"] = _score(target_log, cached_crop)
    if raw_sum == 0 and requested > 0:
        result["status"] = "infeasible_zero_prediction_sum"
        return result
    scale = requested / raw_sum if raw_sum else None
    if scale is not None and not np.isfinite(scale):
        raise ValueError("The requested scale exceeds float64 range.")
    if requested > 0 and scale == 0:
        raise ValueError("The requested scale underflows float64.")
    corrected = raw * scale if scale is not None else raw
    with np.errstate(over="ignore"):
        corrected_sum = float(corrected.sum())
    if not np.isfinite(corrected_sum):
        raise ValueError("The corrected concentration sum exceeds float64 range.")
    corrected_mask = corrected > THRESHOLD
    corrected_iou = _mask_iou(target_mask, corrected_mask)
    gained, lost = corrected_mask & ~raw_mask, raw_mask & ~corrected_mask
    result.update(
        scale=scale, corrected_sum=corrected_sum,
        corrected_iou=corrected_iou,
        delta_iou=corrected_iou - raw_iou if None not in (corrected_iou, raw_iou) else None,
        threshold_crossings={
            "gained_true_positive": int(np.count_nonzero(gained & target_mask)),
            "gained_false_positive": int(np.count_nonzero(gained & ~target_mask)),
            "lost_true_positive": int(np.count_nonzero(lost & target_mask)),
            "lost_false_positive": int(np.count_nonzero(lost & ~target_mask)),
        },
    )
    if roi is not None:
        corrected_log = encode_log10(corrected[roi])
        corrected_ssim = _score(target_log, corrected_log)
        result.update(
            corrected_log_ssim=corrected_ssim, delta_log_ssim=corrected_ssim - raw_ssim,
            log_ssim_components=_ssim_components(target_log, raw_log, corrected_log),
        )
    return result
