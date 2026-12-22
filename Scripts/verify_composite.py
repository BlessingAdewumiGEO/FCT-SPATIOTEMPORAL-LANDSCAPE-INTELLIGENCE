
import rasterio
import numpy as np
from pathlib import Path

# Project folder
project_folder = Path(
    r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC"
)

# Exported satellite composites
files = {
    "2015": project_folder / "FCT_Landsat_Composite_2015.tif",
    "2020": project_folder / "FCT_Landsat_Composite_2020.tif",
    "2025": project_folder / "FCT_Landsat_Composite_2025.tif"
}

results = {}

for year, filepath in files.items():

    print(f"\n{'=' * 50}")
    print(f"COMPOSITE: {year}")
    print(f"{'=' * 50}")

    if not filepath.exists():
        print(f"ERROR: File not found: {filepath}")
        continue

    with rasterio.open(filepath) as src:

        valid_pixels = src.dataset_mask()
        valid_percentage = (
            np.count_nonzero(valid_pixels) /
            valid_pixels.size * 100
        )

        results[year] = {
            "crs": src.crs,
            "resolution": src.res,
            "bands": src.count,
            "width": src.width,
            "height": src.height,
            "bounds": src.bounds,
            "transform": src.transform
        }

        print("Filename:", filepath.name)
        print("CRS:", src.crs)
        print("Resolution:", src.res)
        print("Number of bands:", src.count)
        print("Dimensions:", src.width, "x", src.height)
        print("Bounds:", src.bounds)
        print("Transform:", src.transform)
        print("Data types:", src.dtypes)
        print("NoData value:", src.nodata)
        print(f"Valid pixel coverage: {valid_percentage:.4f}%")

# Compare the three exported files
print("\n" + "=" * 50)
print("CROSS-YEAR CONSISTENCY CHECK")
print("=" * 50)

if len(results) == 3:
    reference = results["2015"]

    for year in ["2020", "2025"]:
        current = results[year]

        print(f"\n2015 vs {year}")
        print("Same CRS:", reference["crs"] == current["crs"])
        print("Same resolution:", reference["resolution"] == current["resolution"])
        print("Same band count:", reference["bands"] == current["bands"])
        print("Same dimensions:",
              reference["width"] == current["width"] and
              reference["height"] == current["height"])
        print("Same bounds:", reference["bounds"] == current["bounds"])
        print("Same pixel alignment:",
              reference["transform"] == current["transform"])


import rasterio
import numpy as np
from pathlib import Path

project_folder = Path(
    r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC"
)

files = {
    "2015": project_folder / "FCT_Landsat_Composite_2015.tif",
    "2020": project_folder / "FCT_Landsat_Composite_2020.tif",
    "2025": project_folder / "FCT_Landsat_Composite_2025.tif"
}

band_names = [
    "Blue", "Green", "Red",
    "NIR", "SWIR1", "SWIR2"
]

for year, filepath in files.items():

    print("\n" + "=" * 55)
    print(f"DATA VALIDITY CHECK: {year}")
    print("=" * 55)

    with rasterio.open(filepath) as src:

        data = src.read()

        # Check for non-finite values
        finite_mask = np.isfinite(data)
        non_finite = np.count_nonzero(~finite_mask)

        # Check pixels where all six bands are exactly zero
        all_zero_pixels = np.all(data == 0, axis=0)
        zero_count = np.count_nonzero(all_zero_pixels)

        total_pixels = src.width * src.height

        print("Total pixels:", total_pixels)
        print("Non-finite values:", non_finite)

        print(
            "Pixels with all six bands equal to zero:",
            zero_count
        )

        print(
            "Percentage of all-zero pixels:",
            round(zero_count / total_pixels * 100, 4), "%"
        )

        print("\nBAND STATISTICS")

        for i, band_name in enumerate(band_names):

            band = data[i]
            values = band[np.isfinite(band)]

            if values.size == 0:
                print(f"{band_name}: No finite values")
                continue

            print(f"\n{band_name}")
            print("Minimum:", np.min(values))
            print("Maximum:", np.max(values))
            print("Mean:", np.mean(values))
            print("Median:", np.median(values))
            print("Zero-valued pixels:", np.count_nonzero(values == 0))

        del data

print("\nDATA VALIDITY INSPECTION COMPLETED.")
