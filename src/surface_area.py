"""Chapter 1: Forest Surface Area Estimation via Alpha-Channel Pixelimetry.

Recreates the Python pixel-counting script from Chapter 1 (Figure 1.4) of the report
and computes the total studied surface area of the Forest of Compiègne (including
internal clearings) along with its propagated scale uncertainty.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_FOREST_IMAGE = Path(__file__).resolve().parent.parent / "data" / "maps" / "foret_uniquement.png"

# Map scale bar calibration (Chapter 1.2):
# A 500 m scale bar spans between 152 and 160 pixels depending on stroke thickness.
# Therefore, a 0.5 km x 0.5 km = 0.25 km^2 square corresponds to [152^2, 160^2] pixels.
SCALE_MIN_PX = 152
SCALE_MAX_PX = 160
REFERENCE_AREA_KM2 = 0.25
REFERENCE_PIXELS = (SCALE_MIN_PX**2 + SCALE_MAX_PX**2) / 2.0  # 24,352 px
REFERENCE_PIXELS_UNCERTAINTY = (SCALE_MAX_PX**2 - SCALE_MIN_PX**2) / 2.0  # 1,248 px

# Pre-compression RGBA pixel count recorded in the original report (Chapter 1.2)
REPORT_FOREST_PIXELS = 15_931_212


@dataclass(frozen=True)
class SurfaceAreaResult:
    """Result of the forest surface area estimation."""

    image_width: int
    image_height: int
    non_transparent_pixels: int
    area_km2: float
    uncertainty_km2: float

    @property
    def total_image_pixels(self) -> int:
        return self.image_width * self.image_height


def count_non_transparent_pixels(image_path: Path | str) -> tuple[int, int, int]:
    """Count non-transparent pixels in an RGBA/palette PNG image (Chapter 1, Fig. 1.4).

    Parameters
    ----------
    image_path:
        Path to the isolated forest PNG image with transparent background.

    Returns
    -------
    tuple[int, int, int]
        ``(width, height, non_transparent_pixels)``
    """
    with Image.open(image_path) as img:
        rgba = np.asarray(img.convert("RGBA"))
    height, width = rgba.shape[:2]

    # Channel index 3 is the alpha (opacity) channel; non-zero pixels belong to the forest
    alpha_channel = rgba[:, :, 3]
    non_transparent_pixels = int(np.count_nonzero(alpha_channel))
    return width, height, non_transparent_pixels


def compute_area_from_pixels(
    non_transparent_pixels: int,
    reference_area_km2: float = REFERENCE_AREA_KM2,
    reference_pixels: float = REFERENCE_PIXELS,
    reference_pixels_uncertainty: float = REFERENCE_PIXELS_UNCERTAINTY,
) -> tuple[float, float]:
    """Convert forest pixel count into surface area (km^2) and propagated uncertainty."""
    area_km2 = (non_transparent_pixels * reference_area_km2) / reference_pixels
    uncertainty_km2 = (reference_pixels_uncertainty / reference_pixels) * area_km2
    return area_km2, uncertainty_km2


def estimate_forest_surface_area(image_path: Path | str = DEFAULT_FOREST_IMAGE) -> SurfaceAreaResult:
    """Run the full Chapter 1 surface area & uncertainty calculation on the forest map."""
    width, height, non_transparent_pixels = count_non_transparent_pixels(image_path)
    area_km2, uncertainty_km2 = compute_area_from_pixels(non_transparent_pixels)
    return SurfaceAreaResult(
        image_width=width,
        image_height=height,
        non_transparent_pixels=non_transparent_pixels,
        area_km2=area_km2,
        uncertainty_km2=uncertainty_km2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate the surface area of the Forest of Compiègne via alpha-channel pixel counting."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_FOREST_IMAGE,
        help="Path to the isolated forest PNG map with transparent exterior.",
    )
    args = parser.parse_args()

    result = estimate_forest_surface_area(args.image)
    report_area, report_unc = compute_area_from_pixels(REPORT_FOREST_PIXELS)

    print("=== Chapter 1: Forest Surface Area Estimation ===")
    print(f"Image dimensions           : {result.image_width} x {result.image_height} px ({result.total_image_pixels:,} px)")
    print(f"Scale calibration (0.25km²): {REFERENCE_PIXELS:,.0f} ± {REFERENCE_PIXELS_UNCERTAINTY:,.0f} px")
    print(f"Forest pixels (live image) : {result.non_transparent_pixels:,} px")
    print(f"Estimated area (live)      : {result.area_km2:.2f} ± {result.uncertainty_km2:.2f} km²")
    print(f"Report reference (raw PNG) : {report_area:.2f} ± {report_unc:.2f} km² ({REPORT_FOREST_PIXELS:,} px)")


if __name__ == "__main__":
    main()
