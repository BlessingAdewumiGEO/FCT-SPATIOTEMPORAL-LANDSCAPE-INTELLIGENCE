
from pathlib import Path
import sys
import csv

import numpy as np
import geopandas as gpd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from pyproj import Transformer
from rasterio.features import geometry_mask
from shapely.geometry import mapping


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

PROJECT_DIR = Path(r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC")

RASTER_DIR = PROJECT_DIR / "Classified Maps"

BOUNDARY_DIR = (
    PROJECT_DIR / "Data" / "FCT_Study_Area_Boundary"
)

OUTPUT_DIR = (
    PROJECT_DIR / "Maps and Figures" / "Change Detection"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CRS_EXPECTED = "EPSG:32632"
GEOGRAPHIC_CRS = "EPSG:4326"

DPI = 300
COORD_INTERVAL_METRES = 10000
PIXEL_AREA_HA = 0.09

CLASS_NAMES = {
    0: "Built-up",
    1: "Vegetation",
    2: "Water bodies",
    3: "Bare land",
    4: "Wetlands"
}

CLASS_IDS = list(CLASS_NAMES.keys())

# No-change colour
NO_CHANGE_COLOR = "#D9D9D9"

# Twenty different colours for directional transitions
TRANSITION_COLORS = list(
    plt.get_cmap("tab20").colors
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "savefig.dpi": DPI
})


# ============================================================
# 2. DEFINE ALL LAND-COVER TRANSITIONS
# ============================================================

TRANSITIONS = []

for from_id in CLASS_IDS:
    for to_id in CLASS_IDS:

        if from_id != to_id:

            TRANSITIONS.append({
                "from_id": from_id,
                "to_id": to_id,
                "label": (
                    f"{CLASS_NAMES[from_id]} -> "
                    f"{CLASS_NAMES[to_id]}"
                )
            })

# Code 0 represents no change.
# Codes 1-20 represent the directional transitions.

TRANSITION_LOOKUP = {}

for index, transition in enumerate(TRANSITIONS, start=1):

    pair = (
        transition["from_id"],
        transition["to_id"]
    )

    TRANSITION_LOOKUP[pair] = index

# Final map colour sequence:
# 0 = No change
# 1-20 = Individual transitions

MAP_COLORS = [
    NO_CHANGE_COLOR
] + TRANSITION_COLORS

CHANGE_CMAP = ListedColormap(MAP_COLORS)


# ============================================================
# 3. FIND FCT BOUNDARY
# ============================================================

def find_boundary():

    if not BOUNDARY_DIR.exists():

        raise FileNotFoundError(
            f"Boundary folder not found: {BOUNDARY_DIR}"
        )

    files = list(BOUNDARY_DIR.rglob("*.shp"))

    preferred = [
        p for p in files
        if "fct" in p.stem.lower()
    ]

    if len(preferred) == 1:
        return preferred[0]

    if len(files) == 1:
        return files[0]

    raise FileNotFoundError(
        "Could not uniquely identify FCT boundary shapefile. "
        f"Files found: {[str(p) for p in files]}"
    )


def load_boundary():

    boundary = gpd.read_file(find_boundary())

    if boundary.empty or boundary.crs is None:

        raise ValueError(
            "Boundary is empty or has no defined CRS."
        )

    boundary = boundary[
        boundary.geometry.notna()
        & ~boundary.geometry.is_empty
    ].copy()

    return boundary.to_crs(CRS_EXPECTED)


# ============================================================
# 4. CLASSIFIED RASTER PATHS
# ============================================================

def raster_path(year):

    path = (
        RASTER_DIR
        / f"FCT_LULC_Classification_{year}.tif"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Classified raster not found: {path}"
        )

    return path


# ============================================================
# 5. READ AND VALIDATE CLASSIFIED RASTERS
# ============================================================

def read_and_validate_rasters(
    year_a,
    year_b,
    boundary
):

    path_a = raster_path(year_a)
    path_b = raster_path(year_b)

    with rasterio.open(path_a) as a, rasterio.open(path_b) as b:

        if a.crs is None or b.crs is None:

            raise ValueError(
                "One or both classified rasters have no CRS."
            )

        if (
            a.crs.to_string() != CRS_EXPECTED
            or b.crs.to_string() != CRS_EXPECTED
        ):

            raise ValueError(
                f"Both rasters must use {CRS_EXPECTED}. "
                f"Found {a.crs} and {b.crs}."
            )

        same_grid = (
            a.width == b.width
            and a.height == b.height
            and a.transform == b.transform
            and a.crs == b.crs
        )

        if not same_grid:

            raise ValueError(
                f"The {year_a} and {year_b} rasters "
                "are not on exactly the same grid. "
                "Align them before change detection."
            )

        arr_a = a.read(1)
        arr_b = b.read(1)

        transform = a.transform
        bounds = a.bounds

        nodata_a = a.nodata
        nodata_b = b.nodata

    # Accept only the five defined LULC classes
    valid = (
        np.isin(arr_a, CLASS_IDS)
        & np.isin(arr_b, CLASS_IDS)
    )

    if nodata_a is not None:
        valid &= arr_a != nodata_a

    if nodata_b is not None:
        valid &= arr_b != nodata_b

    # Restrict analysis to the FCT boundary
    boundary_shapes = [
        mapping(g)
        for g in boundary.geometry
        if g is not None and not g.is_empty
    ]

    inside = geometry_mask(
        boundary_shapes,
        out_shape=arr_a.shape,
        transform=transform,
        invert=True,
        all_touched=False
    )

    valid &= inside

    if not np.any(valid):

        raise ValueError(
            f"No valid classified pixels for "
            f"{year_a}-{year_b}."
        )

    return arr_a, arr_b, valid, bounds


# ============================================================
# 6. CREATE DETAILED TRANSITION RASTER
# ============================================================

def create_transition_raster(
    arr_a,
    arr_b,
    valid
):

    # -1 = Invalid/outside study area
    #  0 = No change
    #  1-20 = Individual transitions

    transition_map = np.full(
        arr_a.shape,
        -1,
        dtype=np.int16
    )

    unchanged = (
        valid
        & (arr_a == arr_b)
    )

    transition_map[unchanged] = 0

    for pair, code in TRANSITION_LOOKUP.items():

        from_id, to_id = pair

        mask = (
            valid
            & (arr_a == from_id)
            & (arr_b == to_id)
        )

        transition_map[mask] = code

    return transition_map


# ============================================================
# 7. CALCULATE TRANSITION STATISTICS
# ============================================================

def calculate_transition_statistics(
    transition_map,
    valid
):

    total_pixels = int(np.count_nonzero(valid))

    unchanged_pixels = int(
        np.count_nonzero(
            transition_map == 0
        )
    )

    changed_pixels = total_pixels - unchanged_pixels

    statistics = []

    for pair, code in TRANSITION_LOOKUP.items():

        from_id, to_id = pair

        count = int(
            np.count_nonzero(
                transition_map == code
            )
        )

        area_ha = count * PIXEL_AREA_HA

        percentage = (
            count / total_pixels * 100
            if total_pixels else 0
        )

        statistics.append({
            "transition": (
                f"{CLASS_NAMES[from_id]} -> "
                f"{CLASS_NAMES[to_id]}"
            ),
            "from_class": CLASS_NAMES[from_id],
            "to_class": CLASS_NAMES[to_id],
            "pixels": count,
            "area_ha": area_ha,
            "percentage": percentage
        })

    changed_area_ha = changed_pixels * PIXEL_AREA_HA
    unchanged_area_ha = unchanged_pixels * PIXEL_AREA_HA

    changed_pct = (
        changed_pixels / total_pixels * 100
        if total_pixels else 0
    )

    unchanged_pct = (
        unchanged_pixels / total_pixels * 100
        if total_pixels else 0
    )

    return {
        "total_pixels": total_pixels,
        "changed_pixels": changed_pixels,
        "unchanged_pixels": unchanged_pixels,
        "changed_area_ha": changed_area_ha,
        "unchanged_area_ha": unchanged_area_ha,
        "changed_pct": changed_pct,
        "unchanged_pct": unchanged_pct,
        "statistics": statistics
    }


# ============================================================
# 8. WRITE DETAILED TRANSITION CSV
# ============================================================

def write_transition_statistics(
    year_a,
    year_b,
    results
):

    out_csv = (
        OUTPUT_DIR
        / f"FCT_LULC_Transition_Statistics_{year_a}_{year_b}.csv"
    )

    with out_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "FCT LULC DETAILED TRANSITION STATISTICS"
        ])

        writer.writerow([
            "Comparison",
            f"{year_a}-{year_b}"
        ])

        writer.writerow([
            "Total valid pixels",
            results["total_pixels"]
        ])

        writer.writerow([
            "Changed area (ha)",
            round(results["changed_area_ha"], 2)
        ])

        writer.writerow([
            "Unchanged area (ha)",
            round(results["unchanged_area_ha"], 2)
        ])

        writer.writerow([])

        writer.writerow([
            "From class",
            "To class",
            "Transition",
            "Pixels",
            "Area (ha)",
            "Percentage (%)"
        ])

        for item in results["statistics"]:

            writer.writerow([
                item["from_class"],
                item["to_class"],
                item["transition"],
                item["pixels"],
                round(item["area_ha"], 2),
                round(item["percentage"], 4)
            ])

    return out_csv


# ============================================================
# 9. WRITE TRANSITION MATRIX
# ============================================================

def write_transition_matrix(
    year_a,
    year_b,
    arr_a,
    arr_b,
    valid
):

    out_csv = (
        OUTPUT_DIR
        / f"FCT_LULC_Transition_Matrix_{year_a}_{year_b}.csv"
    )

    matrix = np.zeros(
        (5, 5),
        dtype=np.int64
    )

    for from_id in CLASS_IDS:

        for to_id in CLASS_IDS:

            matrix[from_id, to_id] = np.count_nonzero(
                valid
                & (arr_a == from_id)
                & (arr_b == to_id)
            )

    with out_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            f"Transition matrix: {year_a} to {year_b}"
        ])

        writer.writerow(
            ["From \\ To"]
            + [CLASS_NAMES[i] for i in CLASS_IDS]
        )

        for from_id in CLASS_IDS:

            writer.writerow(
                [CLASS_NAMES[from_id]]
                + [
                    int(matrix[from_id, to_id])
                    for to_id in CLASS_IDS
                ]
            )

        writer.writerow([])

        writer.writerow([
            "Area unit: hectares"
        ])

        writer.writerow(
            ["From \\ To"]
            + [CLASS_NAMES[i] for i in CLASS_IDS]
        )

        for from_id in CLASS_IDS:

            writer.writerow(
                [CLASS_NAMES[from_id]]
                + [
                    round(
                        matrix[from_id, to_id]
                        * PIXEL_AREA_HA,
                        2
                    )
                    for to_id in CLASS_IDS
                ]
            )

    return matrix, out_csv


# ============================================================
# 10. GEOGRAPHIC COORDINATE LABELS
# ============================================================

def add_coordinate_labels(ax, bounds):

    xmin, ymin, xmax, ymax = bounds

    transformer = Transformer.from_crs(
        CRS_EXPECTED,
        GEOGRAPHIC_CRS,
        always_xy=True
    )

    x_ticks = np.linspace(xmin, xmax, 6)
    y_ticks = np.linspace(ymin, ymax, 6)

    lon_labels = []

    for x in x_ticks:

        lon, _ = transformer.transform(
            float(x),
            (ymin + ymax) / 2
        )

        lon_labels.append(
            f"{abs(lon):.2f}°"
            f"{'E' if lon >= 0 else 'W'}"
        )

    lat_labels = []

    for y in y_ticks:

        _, lat = transformer.transform(
            (xmin + xmax) / 2,
            float(y)
        )

        lat_labels.append(
            f"{abs(lat):.2f}°"
            f"{'N' if lat >= 0 else 'S'}"
        )

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(
        lon_labels,
        fontsize=6.5
    )

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(
        lat_labels,
        fontsize=6.5
    )

    ax.tick_params(
        axis="both",
        direction="out",
        length=3,
        width=0.7,
        labeltop=True,
        labelbottom=True,
        labelleft=True,
        labelright=True,
        pad=3
    )

    ax.set_xlabel(
        "Longitude (°E)",
        fontsize=7
    )

    ax.set_ylabel(
        "Latitude (°N)",
        fontsize=7
    )

    ax.grid(False)


# ============================================================
# 11. SCALE BAR
# ============================================================

def add_scale_bar(ax, bounds):

    xmin, ymin, xmax, ymax = bounds

    width = xmax - xmin

    target = width / 5

    magnitude = 10 ** np.floor(
        np.log10(target)
    )

    fraction = target / magnitude

    nice = (
        5 if fraction >= 5
        else 2 if fraction >= 2
        else 1
    )

    length = nice * magnitude

    x0 = xmax - length - width * 0.035

    y0 = ymin + (ymax - ymin) * 0.055

    bar_h = (ymax - ymin) * 0.009

    half = length / 2

    ax.text(
        x0 + length / 2,
        y0 + bar_h * 3.0,
        f"Scale 1:{int(round(width / ((0.65 * 11.69) * 0.0254))):,}",
        ha="center",
        va="bottom",
        fontsize=6.7,
        fontweight="bold",
        zorder=10
    )

    ax.add_patch(
        mpatches.Rectangle(
            (x0, y0),
            half,
            bar_h,
            facecolor="#17202A",
            edgecolor="#17202A",
            linewidth=0.5,
            zorder=9
        )
    )

    ax.add_patch(
        mpatches.Rectangle(
            (x0 + half, y0),
            half,
            bar_h,
            facecolor="white",
            edgecolor="#17202A",
            linewidth=0.5,
            zorder=9
        )
    )

    label_y = y0 - bar_h * 1.3

    ax.text(
        x0, label_y, "0",
        ha="center",
        va="top",
        fontsize=6
    )

    ax.text(
        x0 + half,
        label_y,
        f"{length / 2000:g}",
        ha="center",
        va="top",
        fontsize=6
    )

    ax.text(
        x0 + length,
        label_y,
        f"{length / 1000:g} km",
        ha="center",
        va="top",
        fontsize=6
    )


# ============================================================
# 12. MAP LEGEND AND SUMMARY
# ============================================================

def add_side_panel(fig, year_a, year_b, results):

    panel = fig.add_axes([
        0.735, 0.15, 0.235, 0.73
    ])

    panel.axis("off")

    # North arrow
    panel.annotate(
        "N",
        xy=(0.50, 0.98),
        xytext=(0.50, 0.86),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        arrowprops=dict(
            facecolor="#17202A",
            edgecolor="#17202A",
            width=2.5,
            headwidth=9,
            headlength=10
        )
    )

    # Detailed transition legend
    handles = [
        mpatches.Patch(
            facecolor=NO_CHANGE_COLOR,
            edgecolor="#444444",
            label="No change"
        )
    ]

    for index, transition in enumerate(
        TRANSITIONS
    ):

        handles.append(
            mpatches.Patch(
                facecolor=TRANSITION_COLORS[index],
                edgecolor="#444444",
                label=transition["label"]
            )
        )

    legend = panel.legend(
        handles=handles,
        title="LULC TRANSITIONS",
        loc="upper left",
        bbox_to_anchor=(0.00, 0.77),
        ncol=2,
        fontsize=5.1,
        frameon=True,
        fancybox=False,
        framealpha=1,
        facecolor="white",
        edgecolor="#667085",
        borderpad=0.65,
        labelspacing=0.55,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.8
    )

    legend.get_title().set_fontsize(7)
    legend.get_title().set_fontweight("bold")

    # Summary
    panel.text(
        0.02,
        0.31,
        "CHANGE SUMMARY",
        transform=panel.transAxes,
        fontsize=7.5,
        fontweight="bold",
        va="top"
    )

    summary = (
        f"Study area: FCT, Nigeria\n"
        f"Period: {year_a}-{year_b}\n"
        f"Changed area: "
        f"{results['changed_area_ha']:,.2f} ha\n"
        f"Changed: {results['changed_pct']:.2f}%\n"
        f"Unchanged area: "
        f"{results['unchanged_area_ha']:,.2f} ha\n"
        f"Unchanged: {results['unchanged_pct']:.2f}%\n"
        f"Pixel size: 30 m\n"
        f"Projection: WGS 84 / UTM 32N\n"
        f"EPSG:32632"
    )

    panel.text(
        0.02,
        0.27,
        summary,
        transform=panel.transAxes,
        fontsize=6.2,
        va="top",
        linespacing=1.45
    )

    panel.text(
        0.02,
        0.025,
        "Source: Classified Landsat LULC rasters\n"
        "FCT administrative boundary",
        transform=panel.transAxes,
        fontsize=5.8,
        va="bottom",
        linespacing=1.4
    )


# ============================================================
# 13. CREATE DETAILED CHANGE DETECTION MAP
# ============================================================

def create_change_map(
    year_a,
    year_b,
    boundary
):

    print(
        f"\nCreating detailed transition map: "
        f"{year_a}-{year_b}"
    )

    arr_a, arr_b, valid, bounds = (
        read_and_validate_rasters(
            year_a,
            year_b,
            boundary
        )
    )

    transition_map = create_transition_raster(
        arr_a,
        arr_b,
        valid
    )

    results = calculate_transition_statistics(
        transition_map,
        valid
    )

    matrix, matrix_path = write_transition_matrix(
        year_a,
        year_b,
        arr_a,
        arr_b,
        valid
    )

    statistics_path = write_transition_statistics(
        year_a,
        year_b,
        results
    )

    # Mask invalid pixels
    display_map = np.ma.masked_where(
        transition_map < 0,
        transition_map
    )

    # Map layout
    fig = plt.figure(
        figsize=(11.69, 8.27),
        facecolor="white"
    )

    ax = fig.add_axes([
        0.075, 0.18, 0.63, 0.70
    ])

    xmin, ymin, xmax, ymax = bounds

    pad_x = (xmax - xmin) * 0.035
    pad_y = (ymax - ymin) * 0.035

    map_bounds = (
        xmin - pad_x,
        ymin - pad_y,
        xmax + pad_x,
        ymax + pad_y
    )

    # Display individual transitions
    ax.imshow(
        display_map,
        extent=(
            xmin,
            xmax,
            ymin,
            ymax
        ),
        origin="upper",
        cmap=CHANGE_CMAP,
        vmin=-0.5,
        vmax=20.5,
        interpolation="nearest",
        zorder=2
    )

    # FCT boundary
    boundary.to_crs(CRS_EXPECTED).boundary.plot(
        ax=ax,
        color="#17202A",
        linewidth=1.0,
        zorder=5
    )

    ax.set_xlim(
        map_bounds[0],
        map_bounds[2]
    )

    ax.set_ylim(
        map_bounds[1],
        map_bounds[3]
    )

    add_coordinate_labels(ax, map_bounds)

    add_scale_bar(ax, map_bounds)

    for spine in ax.spines.values():

        spine.set_visible(True)
        spine.set_color("#17202A")
        spine.set_linewidth(1.2)

    add_side_panel(
        fig,
        year_a,
        year_b,
        results
    )

    # Main title
    fig.text(
        0.50,
        0.955,
        (
            "LAND USE / LAND COVER TRANSITION MAP: "
            f"FCT, NIGERIA ({year_a}-{year_b})"
        ),
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#17202A"
    )

    # Map projection information
    fig.text(
        0.50,
        0.075,
        (
            "Map projection: WGS 84 / UTM Zone 32N "
            "(EPSG:32632) | "
            "Frame coordinates: WGS 84 geographic "
            "(EPSG:4326)"
        ),
        ha="center",
        fontsize=6.5
    )

    fig.text(
        0.50,
        0.055,
        (
            "Each colour represents a specific "
            "directional LULC transition between "
            "the two classified years."
        ),
        ha="center",
        fontsize=6.2
    )

    # Outer neatline
    fig.add_artist(
        mpatches.Rectangle(
            (0.025, 0.025),
            0.95,
            0.95,
            transform=fig.transFigure,
            fill=False,
            edgecolor="#17202A",
            linewidth=1.0,
            zorder=100
        )
    )

    # Save outputs
    png_path = (
        OUTPUT_DIR
        / f"FCT_LULC_Transition_Map_{year_a}_{year_b}.png"
    )

    pdf_path = (
        OUTPUT_DIR
        / f"FCT_LULC_Transition_Map_{year_a}_{year_b}.pdf"
    )

    fig.savefig(
        png_path,
        dpi=DPI,
        facecolor="white"
    )

    fig.savefig(
        pdf_path,
        facecolor="white"
    )

    plt.close(fig)

    # Print summary
    print("\nTRANSITION SUMMARY")
    print("-" * 55)

    print(
        f"Total valid pixels: "
        f"{results['total_pixels']:,}"
    )

    print(
        f"Changed area: "
        f"{results['changed_area_ha']:,.2f} ha"
    )

    print(
        f"Unchanged area: "
        f"{results['unchanged_area_ha']:,.2f} ha"
    )

    print(
        f"Changed percentage: "
        f"{results['changed_pct']:.2f}%"
    )

    print("\nINDIVIDUAL LULC TRANSITIONS")

    for item in results["statistics"]:

        if item["pixels"] > 0:

            print(
                f"{item['transition']}: "
                f"{item['area_ha']:,.2f} ha "
                f"({item['percentage']:.2f}%)"
            )

    print("\nOUTPUT FILES")
    print(f"PNG: {png_path}")
    print(f"PDF: {pdf_path}")
    print(f"Matrix: {matrix_path}")
    print(f"Statistics: {statistics_path}")


# ============================================================
# 14. MAIN PROGRAM
# ============================================================

def main():

    print("=" * 65)
    print("FCT LULC DETAILED CHANGE DETECTION")
    print("=" * 65)

    print(f"Project: {PROJECT_DIR}")
    print(f"Output: {OUTPUT_DIR}")

    print(
        "Analysis: Twenty directional transitions "
        "plus no change"
    )

    boundary = load_boundary()

    comparisons = [
        (2015, 2020),
        (2020, 2025),
        (2015, 2025)
    ]

    for year_a, year_b in comparisons:

        create_change_map(
            year_a,
            year_b,
            boundary
        )

    print("\n" + "=" * 65)
    print("DETAILED CHANGE DETECTION COMPLETED")
    print("=" * 65)

    print(f"Outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":

    try:

        main()

    except Exception as exc:

        print("\nCHANGE DETECTION FAILED")
        print("=" * 60)
        print(f"Error: {exc}")

        sys.exit(1)
