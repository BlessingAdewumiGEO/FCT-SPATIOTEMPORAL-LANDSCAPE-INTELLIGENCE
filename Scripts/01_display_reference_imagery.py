
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from shapely.geometry import mapping


# ============================================================
# 1. PROJECT DIRECTORIES
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC"
)

DATA_DIR = PROJECT_DIR / "Data"
COMPOSITE_DIR = DATA_DIR / "Composites"

BOUNDARY_DIR = DATA_DIR / "FCT_Study_Area_Boundary"
BOUNDARY_FILE = (
    BOUNDARY_DIR / "FCT_Study_Area_Boundary.shp"
)

OUTPUT_DIR = PROJECT_DIR / "Maps and Figures"

COMPOSITES = {
    2015: COMPOSITE_DIR / "FCT_Landsat_Composite_2015.tif",
    2020: COMPOSITE_DIR / "FCT_Landsat_Composite_2020.tif",
    2025: COMPOSITE_DIR / "FCT_Landsat_Composite_2025.tif",
}

EXPECTED_CRS = "EPSG:32632"
EXPECTED_RESOLUTION = (30.0, 30.0)
EXPECTED_BANDS = 6


# ============================================================
# 2. VERIFY PROJECT FILES
# ============================================================

print("\n" + "=" * 65)
print("FCT LANDSAT REFERENCE IMAGERY DISPLAY")
print("=" * 65)

required_directories = [
    PROJECT_DIR,
    DATA_DIR,
    COMPOSITE_DIR,
    BOUNDARY_DIR,
    OUTPUT_DIR,
]

for directory in required_directories:

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Required directory not found:\n{directory}"
        )

if not BOUNDARY_FILE.is_file():
    raise FileNotFoundError(
        f"FCT shapefile not found:\n{BOUNDARY_FILE}"
    )

for year, filepath in COMPOSITES.items():

    if not filepath.is_file():
        raise FileNotFoundError(
            f"{year} composite not found:\n{filepath}"
        )

print("[OK] All project directories verified.")
print("[OK] FCT boundary shapefile located.")
print("[OK] All three Landsat composites located.")


# ============================================================
# 3. LOAD AND VALIDATE FCT BOUNDARY
# ============================================================

print("\nLoading FCT boundary...")

boundary = gpd.read_file(BOUNDARY_FILE)

if boundary.empty:
    raise ValueError("The FCT shapefile contains no features.")

if boundary.crs is None:
    raise ValueError(
        "FCT boundary has no defined coordinate reference system."
    )

boundary = boundary[
    boundary.geometry.notna()
    & ~boundary.geometry.is_empty
].copy()

if boundary.empty:
    raise ValueError("No usable boundary geometry was found.")

if not boundary.geometry.is_valid.all():
    raise ValueError(
        "Invalid boundary geometry detected. "
        "Please inspect the original shapefile."
    )

print(f"[OK] Boundary features: {len(boundary)}")
print(f"[OK] Original CRS: {boundary.crs}")


# ============================================================
# 4. CHECK RASTER GRID COMPATIBILITY
# ============================================================

print("\nChecking raster properties...")

reference_grid = None

for year, filepath in COMPOSITES.items():

    with rasterio.open(filepath) as src:

        if src.crs is None:
            raise ValueError(
                f"{year} raster has no CRS."
            )

        if src.crs.to_string() != EXPECTED_CRS:
            raise ValueError(
                f"{year} raster CRS is {src.crs}; "
                f"expected {EXPECTED_CRS}."
            )

        if src.count != EXPECTED_BANDS:
            raise ValueError(
                f"{year} has {src.count} bands; "
                f"expected {EXPECTED_BANDS}."
            )

        if not np.allclose(
            src.res,
            EXPECTED_RESOLUTION
        ):
            raise ValueError(
                f"{year} resolution is {src.res}; "
                f"expected {EXPECTED_RESOLUTION}."
            )

        grid = (
            src.crs,
            src.transform,
            src.width,
            src.height,
            src.bounds
        )

        if reference_grid is None:
            reference_grid = grid

        elif grid != reference_grid:
            raise ValueError(
                f"{year} raster does not match the "
                "common spatial grid."
            )

        print(
            f"[OK] {year}: {src.width} columns, "
            f"{src.height} rows, {src.res} resolution."
        )

print("[OK] All three rasters share the same spatial grid.")


# ============================================================
# 5. PROJECT BOUNDARY TO RASTER CRS
# ============================================================

boundary_projected = boundary.to_crs(EXPECTED_CRS)

geometries = [
    mapping(geom)
    for geom in boundary_projected.geometry
]


# ============================================================
# 6. DISPLAY THREE-YEAR NATURAL-COLOUR COMPOSITES
# ============================================================

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(21, 9)
)

for ax, (year, filepath) in zip(axes, COMPOSITES.items()):

    print(f"\nPreparing {year} imagery...")

    with rasterio.open(filepath) as src:

        # Landsat natural colour:
        # Red = Band 4
        # Green = Band 3
        # Blue = Band 2

        rgb = src.read(
            [4, 3, 2],
            masked=True
        )

        rgb = np.ma.filled(
            rgb.astype(np.float32),
            np.nan
        )

        # Identify pixels inside the FCT boundary.

        inside_fct = geometry_mask(
            geometries,
            out_shape=(src.height, src.width),
            transform=src.transform,
            invert=True
        )

        valid_pixels = (
            inside_fct
            & np.all(np.isfinite(rgb), axis=0)
        )

        if not valid_pixels.any():
            raise ValueError(
                f"No valid pixels inside the FCT boundary for {year}."
            )

        # Percentile stretch for visualisation only.

        display_rgb = np.zeros_like(
            rgb,
            dtype=np.float32
        )

        for band_index in range(3):

            values = rgb[band_index][valid_pixels]

            lower, upper = np.percentile(
                values,
                [2, 98]
            )

            if upper <= lower:
                raise ValueError(
                    f"Invalid contrast range in {year}, "
                    f"display band {band_index + 1}."
                )

            display_rgb[band_index] = np.clip(
                (rgb[band_index] - lower)
                / (upper - lower),
                0,
                1
            )

        # Convert RGB array into image format.

        display_rgb = np.moveaxis(
            display_rgb,
            0,
            -1
        )

        # Apply FCT mask to the image.

        alpha = valid_pixels.astype(np.float32)

        display_rgba = np.dstack(
            (display_rgb, alpha)
        )

        # Obtain raster extent.

        left, bottom, right, top = src.bounds

        # Display satellite image.

        ax.imshow(
            display_rgba,
            extent=(left, right, bottom, top),
            origin="upper"
        )

        # Overlay FCT boundary.

        boundary_projected.boundary.plot(
            ax=ax,
            color="yellow",
            linewidth=1.0
        )

        ax.set_title(
            f"FCT Landsat Composite {year}",
            fontsize=13,
            fontweight="bold"
        )

        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")

        ax.set_aspect("equal")

        print(f"[OK] {year} display prepared.")


# ============================================================
# 7. SAVE OUTPUT FIGURE
# ============================================================

fig.suptitle(
    "Landsat Natural-Colour Composites of FCT, Abuja",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

output_file = (
    OUTPUT_DIR
    / "FCT_Three_Year_Composite_Preview.png"
)

fig.savefig(
    output_file,
    dpi=200,
    bbox_inches="tight"
)

print("\n" + "=" * 65)
print("REFERENCE IMAGERY DISPLAY COMPLETED")
print("=" * 65)

print(f"Output figure:\n{output_file}")

plt.show()
