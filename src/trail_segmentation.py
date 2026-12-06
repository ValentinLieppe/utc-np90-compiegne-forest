"""Chapter 2 & Annex B: HSV Color-Space Trail Segmentation & Length Calibration.

Recreates and cleans up `Programme distance chemins.py` (Annex B of the report):
1. Converts an RGB/RGBA OpenStreetMap image of the forest into HSV (TSL) color space.
2. Applies empirical threshold masks (H <= 0.35, S <= 0.7, V <= 0.7) to isolate trails.
3. Evaluates segmentation uncertainty across the 15 manual 10x10 validation patches.
4. Calibrates pixel counts against the 3.60 km reference trail (`Foret-test.jpg`) to
   estimate the total cumulative trail length and its propagated uncertainty.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

DATA_MAPS_DIR = Path(__file__).resolve().parent.parent / "data" / "maps"
DEFAULT_FOREST_MAP = DATA_MAPS_DIR / "foret_uniquement.png"
DEFAULT_CALIBRATION_MAP = DATA_MAPS_DIR / "Foret-test.jpg"

# Reference calibration trail length measured on umap.openstreetmap.fr (Chapter 2.3)
CALIBRATION_DISTANCE_KM = 3.60

# Pre-compression JPEG pixel count recorded in the original report (Chapter 2.1)
REPORT_TOTAL_TRAIL_PIXELS = 1_156_498
REPORT_CALIBRATION_PIXELS = 3_930

# Fifteen 10x10 pixel validation squares from Table 2.1 / Table 2.2 (Chapter 2.2):
# Tuple format: (manual_trail_pixels, program_trail_pixels)
VALIDATION_PATCHES_10X10: list[tuple[int, int]] = [
    (36, 37),
    (44, 43),
    (38, 35),
    (31, 36),
    (37, 33),
    (31, 35),
    (33, 37),
    (44, 46),
    (40, 34),
    (37, 32),
    (42, 41),
    (42, 46),
    (32, 36),
    (31, 33),
    (38, 43),
]


@dataclass(frozen=True)
class TrailLengthResult:
    """Summary of trail segmentation, calibration, and total length calculation."""

    calibration_pixels: int
    calibration_uncertainty_px: int
    total_trail_pixels: int
    total_trail_uncertainty_px: int
    relative_pixel_error_pct: float
    total_distance_km: float
    distance_uncertainty_km: float


def load_rgb_uint8(image_path: Path | str) -> np.ndarray:
    """Load a JPEG or PNG map as an RGB uint8 array, compositing transparency over white.

    In the original script (`Programme distance chemins.py`), transparency in PNG files
    mapped to `(0, 0, 0, 0)`, which fell below the `V <= 0.7` threshold unless flattened
    onto a white background `(255, 255, 255)` (`V = 1.0 > 0.7`). Compositing RGBA/palette
    PNGs over white makes the script work seamlessly on both `.jpg` and `.png` inputs.
    """
    with Image.open(image_path) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")
        else:
            rgb = img.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def convertir_hsv(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert an RGB [0..255] image array to HSV (TSL) in [0..1] (Annex B implementation).

    Preserves the exact vectorized `np.select` formulation written for the NP90 report.
    """
    img = image.astype(np.float64) / 255.0
    max_c = np.max(img, axis=2)
    min_c = np.min(img, axis=2)
    delta = max_c - min_c

    with np.errstate(divide="ignore", invalid="ignore"):
        cond_h = [
            delta == 0,
            max_c - img[:, :, 1] == 0,
            max_c == img[:, :, 2],
            max_c == img[:, :, 0],
        ]
        choice_h = [
            0.0,
            (img[:, :, 2] - img[:, :, 0]) / delta + 2.0,
            (img[:, :, 0] - img[:, :, 1]) / delta + 4.0,
            ((img[:, :, 1] - img[:, :, 2]) / delta) % 6.0,
        ]
        H = np.select(cond_h, choice_h) / 6.0

        cond_s = [max_c == 0, max_c != 0]
        choice_s = [0.0, delta / max_c]
        S = np.select(cond_s, choice_s)

    V = max_c
    HSV = np.stack((H, S, V), axis=2)
    return HSV, H, S, V


def extract_trail_mask(
    image_rgb: np.ndarray,
    h_max: float = 0.35,
    s_max: float = 0.70,
    v_max: float = 0.70,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Isolate trail pixels using the HSV thresholds determined in Chapter 2.1.

    Returns
    -------
    tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]
        ``(mask, (H, S, V))`` where ``mask`` has value ``1`` on trails and ``0`` elsewhere.
    """
    HSV, H, S, V = convertir_hsv(image_rgb)
    condlist = [HSV[:, :, 0] > h_max, HSV[:, :, 1] > s_max, HSV[:, :, 2] > v_max]
    choiselist = [0, 0, 0]
    mask = np.select(condlist, choiselist, default=1)
    return mask, (H, S, V)


def compute_empirical_pixel_error_pct(
    patches: list[tuple[int, int]] = VALIDATION_PATCHES_10X10,
) -> float:
    """Compute mean relative pixel-counting error (%) from the 15 10x10 validation patches."""
    normalized_abs_errors = [
        abs(prog - manual) / manual * 100.0 for manual, prog in patches
    ]
    return float(np.mean(normalized_abs_errors))


def compute_distance_and_uncertainty(
    total_pixels: int,
    calibration_pixels: int,
    calibration_distance_km: float = CALIBRATION_DISTANCE_KM,
    error_per_100_px: float | None = None,
) -> TrailLengthResult:
    """Compute cumulative trail network length and propagated uncertainty (Chapters 2.3–2.4)."""
    if error_per_100_px is None:
        # Report rounds 9.512% from Table 2.2 to 9.5 pixels per 100 trail pixels
        error_per_100_px = round(compute_empirical_pixel_error_pct(), 1)

    cal_unc_px = int(round(calibration_pixels * error_per_100_px / 100.0))
    # Note: In Chapter 2.2 (eq. line 369), 1,156,498 * 9.5 / 100 = 109,867 px (~9.5%),
    # though the report wrote 10,986 px (off by a factor of 10 in text) and propagated both.
    # Here we compute the exact first-order relative uncertainty from calibration + total pixels:
    total_unc_px = int(round(total_pixels * error_per_100_px / 100.0))

    distance_km = (calibration_distance_km / calibration_pixels) * total_pixels
    rel_uncertainty = (cal_unc_px / calibration_pixels) + (total_unc_px / total_pixels)
    distance_unc_km = rel_uncertainty * distance_km

    return TrailLengthResult(
        calibration_pixels=calibration_pixels,
        calibration_uncertainty_px=cal_unc_px,
        total_trail_pixels=total_pixels,
        total_trail_uncertainty_px=total_unc_px,
        relative_pixel_error_pct=error_per_100_px,
        total_distance_km=distance_km,
        distance_uncertainty_km=distance_unc_km,
    )


def save_inverted_trail_mask(mask: np.ndarray, output_path: Path | str) -> None:
    """Save the binary trail mask as black trails on white background (like `foret_blanche.png`)."""
    inverted = np.where(mask == 0, 255, 0).astype(np.uint8)
    Image.fromarray(inverted, mode="L").save(output_path)


def plot_hsv_channels(H: np.ndarray, S: np.ndarray, V: np.ndarray, mask: np.ndarray) -> None:
    """Display H, S, V channels and final extracted trail mask (interactive inspection)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, channel, title in zip(
        axes.flat[:3],
        (H, S, V),
        ("Hue (H) Channel", "Saturation (S) Channel", "Value (V) Channel"),
    ):
        im = ax.imshow(channel, cmap="viridis")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    inverted = np.where((mask == 0) | (mask == 1), mask ^ 1, mask)
    axes[1, 1].imshow(inverted, cmap="gray")
    axes[1, 1].set_title("Extracted Trail Network Mask")
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Isolate forest trails in HSV space and estimate cumulative trail length."
    )
    parser.add_argument(
        "--forest-image",
        type=Path,
        default=DEFAULT_FOREST_MAP,
        help="Path to the isolated forest image.",
    )
    parser.add_argument(
        "--calibration-image",
        type=Path,
        default=DEFAULT_CALIBRATION_MAP,
        help="Path to the isolated 3.60 km calibration trail image.",
    )
    parser.add_argument(
        "--save-mask",
        type=Path,
        default=None,
        help="Optional path to save the extracted binary trail mask PNG.",
    )
    parser.add_argument(
        "--plot-hsv",
        action="store_true",
        help="Display Matplotlib figures for H, S, V channels and the final mask.",
    )
    args = parser.parse_args()

    cal_rgb = load_rgb_uint8(args.calibration_image)
    cal_mask, _ = extract_trail_mask(cal_rgb)
    cal_pixels = int(np.sum(cal_mask))

    forest_rgb = load_rgb_uint8(args.forest_image)
    forest_mask, (H, S, V) = extract_trail_mask(forest_rgb)
    forest_pixels = int(np.sum(forest_mask))

    live_res = compute_distance_and_uncertainty(forest_pixels, cal_pixels)
    exact_err = compute_empirical_pixel_error_pct()

    # Report formula values (Chapter 2.3-2.4)
    report_distance_km = (CALIBRATION_DISTANCE_KM / REPORT_CALIBRATION_PIXELS) * REPORT_TOTAL_TRAIL_PIXELS
    report_unc_km = ((373 / REPORT_CALIBRATION_PIXELS) + (10_986 / REPORT_TOTAL_TRAIL_PIXELS)) * report_distance_km

    print("=== Chapter 2: HSV Trail Segmentation & Cumulative Distance ===")
    print(f"15-patch mean relative error : {exact_err:.2f}% (rounded to {live_res.relative_pixel_error_pct:.1f}% in report)")
    print(f"Calibration trail (3.60 km)  : {cal_pixels:,} ± {live_res.calibration_uncertainty_px:,} px (report: 3,930 ± 373 px)")
    print(f"Forest trail pixels (live)   : {forest_pixels:,} px (report raw JPEG: {REPORT_TOTAL_TRAIL_PIXELS:,} px)")
    print(f"Cumulative trail length (live PNG) : {live_res.total_distance_km:,.1f} km")
    print(f"Cumulative trail length (report)   : {report_distance_km:,.1f} ± {report_unc_km:.1f} km")

    if args.save_mask is not None:
        save_inverted_trail_mask(forest_mask, args.save_mask)
        print(f"Saved binary trail mask to: {args.save_mask}")

    if args.plot_hsv:
        plot_hsv_channels(H, S, V, forest_mask)


if __name__ == "__main__":
    main()
