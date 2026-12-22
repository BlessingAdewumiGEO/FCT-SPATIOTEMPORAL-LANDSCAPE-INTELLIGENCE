
# ================================================================
# FCT LAND USE / LAND COVER AREA STATISTICS AND CHANGE ANALYSIS
# Study area: Federal Capital Territory (FCT), Abuja, Nigeria
# Years: 2015, 2020, 2025
# Classification: Random Forest
# CRS: WGS 84 / UTM Zone 32N (EPSG:32632)
# ================================================================

import os
import sys
import warnings
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from rasterio.crs import CRS

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ================================================================
# 1. PROJECT DIRECTORIES
# ================================================================

PROJECT_DIR = r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC"

INPUT_DIR = os.path.join(PROJECT_DIR, "Classified Maps")

OUTPUT_DIR = os.path.join(PROJECT_DIR, "Area Statistics")

CSV_DIR = os.path.join(OUTPUT_DIR, "CSV Results")

EXCEL_DIR = os.path.join(OUTPUT_DIR, "Excel Results")

FIGURE_DIR = os.path.join(PROJECT_DIR, "Maps and Figures")

for folder in [OUTPUT_DIR, CSV_DIR, EXCEL_DIR, FIGURE_DIR]:
    os.makedirs(folder, exist_ok=True)

# ================================================================
# 2. ANALYSIS SETTINGS
# ================================================================

YEARS = [2015, 2020, 2025]

CLASS_NAMES = {
    0: "Built-up",
    1: "Vegetation",
    2: "Water bodies",
    3: "Bare land",
    4: "Wetlands"
}

CLASS_IDS = list(CLASS_NAMES.keys())

EXPECTED_CRS = CRS.from_epsg(32632)

# Consistent class colours across all figures
CLASS_COLORS = {
    0: "#d73027",
    1: "#1a9850",
    2: "#4575b4",
    3: "#d9a441",
    4: "#984ea3"
}

print("=" * 70)
print("FCT LULC AREA STATISTICS AND CHANGE ANALYSIS")
print("=" * 70)

# ================================================================
# 3. LOAD CLASSIFIED MAPS
# ================================================================

rasters = {}
raster_arrays = {}
reference_profile = None
pixel_area_km2 = None

for year in YEARS:

    filename = f"FCT_LULC_Classification_{year}.tif"
    filepath = os.path.join(INPUT_DIR, filename)

    print(f"\nLoading {year}: {filename}")

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Classification map not found: {filepath}"
        )

    with rasterio.open(filepath) as src:

        if src.crs is None:
            raise ValueError(f"{year}: CRS is missing.")

        if src.crs != EXPECTED_CRS:
            raise ValueError(
                f"{year}: Incorrect CRS. Expected EPSG:32632, "
                f"found {src.crs}."
            )

        if src.count != 1:
            raise ValueError(
                f"{year}: Expected a single-band classified raster."
            )

        if src.transform.a == 0 or src.transform.e == 0:
            raise ValueError(f"{year}: Invalid pixel dimensions.")

        if src.transform.a * src.transform.e - (
            src.transform.b * src.transform.d
        ) == 0:
            raise ValueError(f"{year}: Invalid pixel area.")

        array = src.read(1, masked=True)

        raster_arrays[year] = array
        rasters[year] = {
            "shape": src.shape,
            "transform": src.transform,
            "crs": src.crs,
            "nodata": src.nodata,
            "profile": src.profile.copy()
        }

        if reference_profile is None:

            reference_profile = rasters[year]

            pixel_area_m2 = abs(
                src.transform.a * src.transform.e
                - src.transform.b * src.transform.d
            )

            pixel_area_km2 = pixel_area_m2 / 1_000_000

        print(f"  Dimensions: {src.width} x {src.height}")
        print(f"  CRS: {src.crs}")
        print(f"  Pixel area: {pixel_area_m2:.4f} m²")

print("\nAll three classification maps loaded successfully.")

# ================================================================
# 4. CHECK SPATIAL ALIGNMENT
# ================================================================

print("\nChecking spatial alignment...")

for year in YEARS[1:]:

    current = rasters[year]

    if current["shape"] != reference_profile["shape"]:
        raise ValueError(
            f"{year}: Raster dimensions do not match."
        )

    if current["transform"] != reference_profile["transform"]:
        raise ValueError(
            f"{year}: Raster grids are not aligned."
        )

    if current["crs"] != reference_profile["crs"]:
        raise ValueError(
            f"{year}: Coordinate systems do not match."
        )

print("Spatial alignment confirmed for all three years.")

# ================================================================
# 5. VALIDATE CLASS CODES
# ================================================================

print("\nChecking land-cover class values...")

for year in YEARS:

    arr = raster_arrays[year]
    valid = arr.compressed()

    if len(valid) == 0:
        raise ValueError(f"{year}: Raster contains no valid pixels.")

    unique_values = np.unique(valid)

    unexpected = set(unique_values.tolist()) - set(CLASS_IDS)

    if unexpected:
        raise ValueError(
            f"{year}: Unexpected class values found: {unexpected}"
        )

    print(
        f"{year}: Valid pixels = {len(valid):,}; "
        f"Classes = {unique_values.tolist()}"
    )

# ================================================================
# 6. CALCULATE AREA STATISTICS
# ================================================================

print("\nCalculating LULC area statistics...")

area_records = []
percentage_records = []
total_area_records = []

for year in YEARS:

    arr = raster_arrays[year]
    valid = arr.compressed()

    total_pixels = len(valid)
    total_area = total_pixels * pixel_area_km2

    total_area_records.append({
        "Year": year,
        "Total_Valid_Pixels": total_pixels,
        "Total_Area_km2": total_area
    })

    for class_id, class_name in CLASS_NAMES.items():

        pixel_count = int(np.count_nonzero(valid == class_id))

        area_km2 = pixel_count * pixel_area_km2

        percentage = (
            area_km2 / total_area * 100
            if total_area > 0 else 0
        )

        area_records.append({
            "Year": year,
            "Class_ID": class_id,
            "Land_Cover": class_name,
            "Pixel_Count": pixel_count,
            "Area_km2": area_km2
        })

        percentage_records.append({
            "Year": year,
            "Class_ID": class_id,
            "Land_Cover": class_name,
            "Percentage": percentage
        })

        print(
            f"{year} | {class_name:15s} | "
            f"{area_km2:12.3f} km² | "
            f"{percentage:8.2f}%"
        )

area_df = pd.DataFrame(area_records)
percentage_df = pd.DataFrame(percentage_records)
total_area_df = pd.DataFrame(total_area_records)

# ================================================================
# 7. CALCULATE AREA CHANGE AND ANNUAL RATE
# ================================================================

print("\nCalculating land-cover changes...")

area_pivot = area_df.pivot(
    index="Land_Cover",
    columns="Year",
    values="Area_km2"
).reindex([CLASS_NAMES[i] for i in CLASS_IDS])

change_records = []
annual_records = []

periods = [
    (2015, 2020),
    (2020, 2025),
    (2015, 2025)
]

for class_name in area_pivot.index:

    for start_year, end_year in periods:

        start_area = area_pivot.loc[class_name, start_year]
        end_area = area_pivot.loc[class_name, end_year]

        difference = end_area - start_area

        percentage_change = (
            difference / start_area * 100
            if start_area > 0 else np.nan
        )

        annual_change = difference / (end_year - start_year)

        # Compound annual growth rate
        cagr = (
            ((end_area / start_area) ** (
                1 / (end_year - start_year)
            ) - 1) * 100
            if start_area > 0 and end_area > 0
            else np.nan
        )

        change_records.append({
            "Land_Cover": class_name,
            "Period": f"{start_year}-{end_year}",
            "Initial_Area_km2": start_area,
            "Final_Area_km2": end_area,
            "Net_Change_km2": difference,
            "Percentage_Change": percentage_change
        })

        annual_records.append({
            "Land_Cover": class_name,
            "Period": f"{start_year}-{end_year}",
            "Annual_Change_km2_per_year": annual_change,
            "CAGR_Percent": cagr
        })

change_df = pd.DataFrame(change_records)
annual_df = pd.DataFrame(annual_records)

# ================================================================
# 8. TRANSITION MATRICES
# ================================================================

print("\nGenerating LULC transition matrices...")

transition_tables = {}

for start_year, end_year in periods:

    print(f"Processing {start_year}-{end_year}...")

    first = raster_arrays[start_year]
    second = raster_arrays[end_year]

    first_data = first.data
    second_data = second.data

    common_valid = (
        ~np.ma.getmaskarray(first)
        & ~np.ma.getmaskarray(second)
    )

    first_values = first_data[common_valid].astype(int)
    second_values = second_data[common_valid].astype(int)

    if len(first_values) == 0:
        raise ValueError(
            f"No common valid pixels for {start_year}-{end_year}."
        )

    # Rows represent initial classes.
    # Columns represent final classes.
    matrix = np.zeros((5, 5), dtype=np.int64)

    for i in CLASS_IDS:
        for j in CLASS_IDS:
            matrix[i, j] = np.count_nonzero(
                (first_values == i) & (second_values == j)
            )

    matrix_df = pd.DataFrame(
        matrix,
        index=[CLASS_NAMES[i] for i in CLASS_IDS],
        columns=[CLASS_NAMES[i] for i in CLASS_IDS]
    )

    matrix_df.index.name = "From / To"

    transition_tables[f"{start_year}_{end_year}"] = matrix_df

    matrix_area_df = matrix_df.astype(float) * pixel_area_km2

    matrix_area_df.to_csv(
        os.path.join(
            CSV_DIR,
            f"FCT_Transition_Area_{start_year}_{end_year}.csv"
        )
    )

    matrix_df.to_csv(
        os.path.join(
            CSV_DIR,
            f"FCT_Transition_Matrix_{start_year}_{end_year}.csv"
        )
    )

    print(matrix_df)

# ================================================================
# 9. EXPORT CSV RESULTS
# ================================================================

print("\nExporting CSV files...")

area_df.to_csv(
    os.path.join(CSV_DIR, "FCT_LULC_Area_Statistics.csv"),
    index=False
)

percentage_df.to_csv(
    os.path.join(CSV_DIR, "FCT_LULC_Percentage_Statistics.csv"),
    index=False
)

change_df.to_csv(
    os.path.join(CSV_DIR, "FCT_LULC_Change_Statistics.csv"),
    index=False
)

annual_df.to_csv(
    os.path.join(CSV_DIR, "FCT_LULC_Annual_Rate.csv"),
    index=False
)

total_area_df.to_csv(
    os.path.join(CSV_DIR, "FCT_Total_Area.csv"),
    index=False
)

# ================================================================
# 10. EXPORT EXCEL WORKBOOK
# ================================================================

print("\nCreating Excel workbook...")

excel_path = os.path.join(
    EXCEL_DIR,
    "FCT_LULC_Area_Statistics_2015_2025.xlsx"
)

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:

    area_df.to_excel(
        writer, sheet_name="Area Statistics", index=False
    )

    percentage_df.to_excel(
        writer, sheet_name="Percentage", index=False
    )

    change_df.to_excel(
        writer, sheet_name="Area Change", index=False
    )

    annual_df.to_excel(
        writer, sheet_name="Annual Rates", index=False
    )

    total_area_df.to_excel(
        writer, sheet_name="Total Area", index=False
    )

    for period, matrix_df in transition_tables.items():

        matrix_df.to_excel(
            writer,
            sheet_name=f"Transition {period}"
        )

# ================================================================
# 11. FIGURE 7.1: LULC AREA DISTRIBUTION
# ================================================================

print("\nGenerating Figure 7.1...")

fig, ax = plt.subplots(figsize=(12, 7))

class_labels = [CLASS_NAMES[i] for i in CLASS_IDS]

x = np.arange(len(class_labels))
width = 0.24

for index, year in enumerate(YEARS):

    values = area_pivot.loc[class_labels, year].values

    bars = ax.bar(
        x + (index - 1) * width,
        values,
        width,
        label=str(year)
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=8
    )

ax.set_title(
    "Land Use/Land Cover Area Distribution in FCT (2015–2025)",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Land-cover Classes", fontsize=11)
ax.set_ylabel("Area (km²)", fontsize=11)

ax.set_xticks(x)
ax.set_xticklabels(class_labels, rotation=15, ha="right")

ax.legend(title="Year")
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "Figure_7_1_Area_Distribution.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ================================================================
# 12. FIGURE 7.2: PERCENTAGE DISTRIBUTION
# ================================================================

print("Generating Figure 7.2...")

percentage_pivot = percentage_df.pivot(
    index="Year",
    columns="Land_Cover",
    values="Percentage"
).reindex(columns=class_labels)

fig, ax = plt.subplots(figsize=(11, 7))

bottom = np.zeros(len(YEARS))

for class_id in CLASS_IDS:

    class_name = CLASS_NAMES[class_id]

    values = percentage_pivot[class_name].values

    ax.bar(
        [str(y) for y in YEARS],
        values,
        bottom=bottom,
        label=class_name,
        color=CLASS_COLORS[class_id]
    )

    bottom += values

ax.set_title(
    "Percentage Distribution of LULC Classes in FCT",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Year")
ax.set_ylabel("Percentage (%)")

ax.set_ylim(0, 100)
ax.legend(title="Land-cover Class", bbox_to_anchor=(1.02, 1))

ax.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "Figure_7_2_Percentage_Distribution.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ================================================================
# 13. FIGURE 7.3: LULC GAIN AND LOSS
# ================================================================

print("Generating Figure 7.3...")

change_2015_2025 = change_df[
    change_df["Period"] == "2015-2025"
].copy()

fig, ax = plt.subplots(figsize=(11, 7))

colors = [
    "#1a9850" if value >= 0 else "#d73027"
    for value in change_2015_2025["Net_Change_km2"]
]

bars = ax.barh(
    change_2015_2025["Land_Cover"],
    change_2015_2025["Net_Change_km2"],
    color=colors
)

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=4
)

ax.axvline(0, color="black", linewidth=0.8)

ax.set_title(
    "Net LULC Area Change in FCT (2015–2025)",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Net Area Change (km²)")
ax.set_ylabel("Land-cover Class")

ax.grid(axis="x", linestyle="--", alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "Figure_7_3_Gain_Loss.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ================================================================
# 14. FIGURE 7.4: TRANSITION MATRIX HEATMAPS
# ================================================================

print("Generating transition matrix heatmaps...")

for period, matrix_df in transition_tables.items():

    fig, ax = plt.subplots(figsize=(10, 8))

    matrix_area = matrix_df.values * pixel_area_km2

    image = ax.imshow(
        matrix_area,
        cmap="YlGnBu",
        aspect="auto"
    )

    ax.set_xticks(range(5))
    ax.set_yticks(range(5))

    ax.set_xticklabels(class_labels, rotation=30, ha="right")
    ax.set_yticklabels(class_labels)

    ax.set_xlabel("Final Land-cover Class")
    ax.set_ylabel("Initial Land-cover Class")

    ax.set_title(
        f"LULC Transition Matrix ({period.replace('_', '-')})",
        fontsize=13,
        fontweight="bold"
    )

    for i in range(5):
        for j in range(5):

            ax.text(
                j,
                i,
                f"{matrix_area[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="black"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Transition Area (km²)"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            f"Figure_7_4_Transition_{period}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# ================================================================
# 15. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("STAGE 7 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nTOTAL LULC AREA BY YEAR")

print(
    total_area_df.to_string(
        index=False,
        formatters={
            "Total_Area_km2": "{:.3f}".format
        }
    )
)

print("\nAREA STATISTICS")

print(
    area_df.pivot(
        index="Land_Cover",
        columns="Year",
        values="Area_km2"
    ).round(3)
)

print("\nCHANGE STATISTICS: 2015-2025")

print(
    change_2015_2025[
        ["Land_Cover", "Net_Change_km2", "Percentage_Change"]
    ].round(3).to_string(index=False)
)

print("\nOUTPUT DIRECTORIES")

print("CSV results:", CSV_DIR)
print("Excel results:", EXCEL_DIR)
print("Maps and figures:", FIGURE_DIR)

print("\nExcel workbook:", excel_path)

print("\nAll calculations and figures have been exported.")
print("Please inspect the outputs before proceeding to Stage 8.")

print("=" * 70)
