"""
FCT LAND USE / LAND COVER CARTOGRAPHIC MAP PRODUCTION
Study area: Federal Capital Territory, Nigeria
Years: 2015, 2020, 2025
Map CRS: WGS 84 / UTM Zone 32N (EPSG:32632)
Coordinate labels: Geographic WGS 84 longitude and latitude (EPSG:4326)
Output: A4 landscape, PNG (300 DPI) and PDF

Design:
- Geographic longitude/latitude labels around the map frame
- No coordinate grid lines inside the map
- Separate right-hand information panel (legend does not cover the map)
- No basemap
- North arrow beside the map, metric scale bar, neatlines, source and CRS information
"""

from pathlib import Path
import sys

import numpy as np
import geopandas as gpd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import FixedLocator, FuncFormatter
from rasterio.features import geometry_mask
from shapely.geometry import mapping
from pyproj import Transformer

# ---------------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------------------

PROJECT_DIR = Path(r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC")
RASTER_DIR = PROJECT_DIR / "Classified Maps"
BOUNDARY_DIR = PROJECT_DIR / "Data" / "FCT_Study_Area_Boundary"
OUTPUT_DIR = PROJECT_DIR / "Maps and Figures" / "Final LULC Maps"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = [2015, 2020, 2025]
CRS_EXPECTED = "EPSG:32632"
GEOGRAPHIC_CRS = "EPSG:4326"
COORD_INTERVAL_METRES = 10000
DPI = 300

# Basemap is optional. If contextily is installed and internet is available,
# a subdued OSM basemap will be added beneath the semi-transparent LULC.
USE_BASEMAP = True
BASEMAP_PROVIDER_NAME = "OpenStreetMap.Mapnik"
LULC_ALPHA = 0.90

CLASS_NAMES = {
    0: "Built-up",
    1: "Vegetation",
    2: "Water bodies",
    3: "Bare land",
    4: "Wetlands",
}
CLASS_COLORS = {
    0: "#D73027",
    1: "#238B45",
    2: "#3182BD",
    3: "#F1C40F",
    4: "#8064A2",
}
CLASS_IDS = list(CLASS_NAMES)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 8,
    "savefig.dpi": DPI,
})

cmap = ListedColormap([CLASS_COLORS[i] for i in CLASS_IDS])
cmap.set_bad((1, 1, 1, 0))
norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), cmap.N)


# ---------------------------------------------------------------------
# 2. BOUNDARY DISCOVERY AND VALIDATION
# ---------------------------------------------------------------------

def find_fct_boundary():
    if not BOUNDARY_DIR.exists():
        raise FileNotFoundError(f"Boundary directory not found: {BOUNDARY_DIR}")

    shapefiles = list(BOUNDARY_DIR.rglob("*.shp"))
    if not shapefiles:
        raise FileNotFoundError(
            f"No shapefile was found in the FCT boundary folder: {BOUNDARY_DIR}"
        )

    preferred = [p for p in shapefiles if "fct" in p.stem.lower()]
    if len(preferred) == 1:
        selected = preferred[0]
    elif len(preferred) > 1:
        raise RuntimeError(
            "More than one shapefile contains 'FCT'. Please retain or specify "
            "the intended FCT boundary:\n" + "\n".join(map(str, preferred))
        )
    elif len(shapefiles) == 1:
        selected = shapefiles[0]
    else:
        raise RuntimeError(
            "More than one shapefile was found. Please identify the FCT boundary:\n"
            + "\n".join(map(str, shapefiles))
        )

    print(f"FCT boundary: {selected}")
    return selected


def load_boundary():
    boundary = gpd.read_file(find_fct_boundary())
    if boundary.empty:
        raise ValueError("FCT boundary file is empty.")
    if boundary.crs is None:
        raise ValueError(
            "The FCT boundary has no CRS. Assign its correct source CRS in QGIS "
            "before running this script; do not guess the CRS."
        )

    boundary = boundary[
        boundary.geometry.notna() & ~boundary.geometry.is_empty
    ].copy()
    boundary = boundary[boundary.geometry.is_valid].copy()

    if boundary.empty:
        raise ValueError("No valid geometries remain in the FCT boundary.")

    print(f"Boundary features: {len(boundary)}")
    print(f"Original boundary CRS: {boundary.crs}")
    return boundary


# ---------------------------------------------------------------------
# 3. MAP DECORATIONS
# ---------------------------------------------------------------------

def add_north_arrow(panel):
    """Draw a north arrow in the information panel, outside the map."""
    panel.annotate(
        "N",
        xy=(0.50, 0.79),
        xytext=(0.50, 0.63),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        arrowprops=dict(
            facecolor="#17202A",
            edgecolor="#17202A",
            width=3,
            headwidth=11,
            headlength=12,
        ),
        zorder=20,
    )


def add_scale_bar(ax, map_width_metres):
    """Draw a scale bar inside the map frame using map-coordinate units."""
    target = map_width_metres / 5
    magnitude = 10 ** np.floor(np.log10(target))
    fraction = target / magnitude
    nice = 5 if fraction >= 5 else 2 if fraction >= 2 else 1
    total_metres = nice * magnitude
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    bar_x = x1 - total_metres - (x1 - x0) * 0.035
    bar_y = y0 + (y1 - y0) * 0.045
    half = total_metres / 2
    height = (y1 - y0) * 0.009
    ax.add_patch(mpatches.Rectangle((bar_x, bar_y), half, height,
                 facecolor="#17202A", edgecolor="#17202A", linewidth=0.6, zorder=8))
    ax.add_patch(mpatches.Rectangle((bar_x + half, bar_y), half, height,
                 facecolor="white", edgecolor="#17202A", linewidth=0.6, zorder=8))
    # Scale text is clearly positioned ABOVE the bar, without an approximation prefix.
    map_axis_width_inches = 0.625 * 11.69
    denominator = max(1, int(round(map_width_metres / (map_axis_width_inches * 0.0254))))
    label_y = bar_y - height * 1.25
    ax.text(
        bar_x + total_metres / 2, bar_y + height * 2.6,
        f"Scale 1:{denominator:,}",
        ha="center", va="bottom", fontsize=6.8,
        fontweight="bold", color="#17202A", zorder=9,
    )
    ax.text(bar_x, label_y, "0", ha="center", va="top", fontsize=6.5,
            color="#17202A", zorder=9)
    ax.text(bar_x + half, label_y, f"{total_metres / 2000:g}", ha="center",
            va="top", fontsize=6.5, color="#17202A", zorder=9)
    ax.text(bar_x + total_metres, label_y, f"{total_metres / 1000:g} km",
            ha="center", va="top", fontsize=6.5, color="#17202A", zorder=9)


def add_legend(panel):
    handles = [
        mpatches.Patch(
            facecolor=CLASS_COLORS[class_id],
            edgecolor="#333333",
            linewidth=0.5,
            label=CLASS_NAMES[class_id],
        )
        for class_id in CLASS_IDS
    ]
    legend = panel.legend(
        handles=handles,
        title="LAND USE / LAND COVER",
        loc="upper left",
        bbox_to_anchor=(0.04, 0.74),
        borderaxespad=0,
        frameon=True,
        fancybox=False,
        framealpha=1,
        facecolor="white",
        edgecolor="#667085",
        borderpad=0.9,
        labelspacing=0.85,
        handlelength=1.5,
    )
    legend.get_title().set_fontweight("bold")
    legend.get_title().set_fontsize(8)
    legend.get_frame().set_linewidth(0.8)


def add_information_panel(fig, year, map_width_metres):
    """Place the north arrow, legend and map scale text in a clean side panel."""
    panel = fig.add_axes([0.775, 0.19, 0.185, 0.69])
    panel.set_xlim(0, 1)
    panel.set_ylim(0, 1)
    panel.axis("off")

    # North arrow is beside (not on top of) the map.
    panel.annotate("N", xy=(0.50, 0.98), xytext=(0.50, 0.82),
                   xycoords="axes fraction", textcoords="axes fraction",
                   ha="center", va="center", fontsize=12, fontweight="bold",
                   arrowprops=dict(facecolor="#17202A", edgecolor="#17202A",
                                   width=2.5, headwidth=9, headlength=10))

    add_legend(panel)

    panel.text(0.05, 0.25, "MAP INFORMATION", transform=panel.transAxes,
               fontsize=8, fontweight="bold", va="top")
    panel.text(0.05, 0.21,
               f"Federal Capital Territory, Nigeria\nMapping year: {year}\n"
               "Projection: WGS 84 / UTM 32N\nEPSG:32632\n"
               "Raster resolution: 30 m",
               transform=panel.transAxes, fontsize=6.7, va="top", linespacing=1.5)
    panel.text(0.05, 0.045,
               "Source: Landsat satellite imagery\nFCT administrative boundary",
               transform=panel.transAxes, fontsize=6.2, va="bottom", linespacing=1.4)
    return panel


def add_geographic_coordinate_labels(ax, xmin, xmax, ymin, ymax):
    """
    Place WGS 84 longitude/latitude labels around the map frame.
    Tick marks remain on the frame; no grid lines are drawn across the map.
    """
    to_geo = Transformer.from_crs(CRS_EXPECTED, GEOGRAPHIC_CRS, always_xy=True)

    x_ticks = np.arange(
        np.ceil(xmin / COORD_INTERVAL_METRES) * COORD_INTERVAL_METRES,
        xmax + 1, COORD_INTERVAL_METRES
    )
    y_ticks = np.arange(
        np.ceil(ymin / COORD_INTERVAL_METRES) * COORD_INTERVAL_METRES,
        ymax + 1, COORD_INTERVAL_METRES
    )

    # Longitude labels along the bottom and top edges.
    lon_labels = []
    for x in x_ticks:
        lon, _ = to_geo.transform(x, (ymin + ymax) / 2)
        lon_labels.append(f"{abs(lon):.2f}°{'E' if lon >= 0 else 'W'}")

    # Latitude labels along BOTH vertical sides. The y tick positions are
    # deliberately kept in ascending map-coordinate order (south to north),
    # so the labels read from the lowest latitude at the bottom to the
    # highest latitude at the top on both the left and right frame edges.
    lat_labels = []
    for y in y_ticks:
        _, lat = to_geo.transform((xmin + xmax) / 2, float(y))
        lat_labels.append(f"{abs(lat):.2f}°{'N' if lat >= 0 else 'S'}")

    # Set the same ordered y ticks/labels on both sides of the map frame.
    ax.xaxis.set_major_locator(FixedLocator(x_ticks))
    ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xticklabels(lon_labels)
    ax.set_yticklabels(lat_labels)

    ax.tick_params(
        axis="both", which="major",
        direction="out", length=4, width=0.8,
        labelsize=7, pad=5,
        top=True, right=True,
        labeltop=True, labelright=True,
        left=True, labelleft=True,
    )
    ax.set_xlabel("LONGITUDE — WGS 84", fontsize=8, fontweight="bold", labelpad=9)
    ax.set_ylabel("LATITUDE — WGS 84", fontsize=8, fontweight="bold", labelpad=9)
    ax.grid(False)  # Explicitly suppress all internal grid lines.


# ---------------------------------------------------------------------
# 5. CREATE ONE LULC MAP
# ---------------------------------------------------------------------

def create_lulc_map(year, boundary):
    raster_path = RASTER_DIR / f"FCT_LULC_Classification_{year}.tif"
    if not raster_path.exists():
        raise FileNotFoundError(f"Classified raster not found: {raster_path}")

    print("\n" + "=" * 65)
    print(f"GENERATING FCT LULC MAP: {year}")
    print("=" * 65)

    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise ValueError(f"Raster CRS is missing for {year}.")
        if src.crs.to_epsg() != 32632:
            raise ValueError(
                f"{year} raster CRS is {src.crs}, not EPSG:32632. "
                "Reproject it before mapping."
            )

        boundary_projected = boundary.to_crs(src.crs)
        raster = src.read(1)

        inside_boundary = geometry_mask(
            [mapping(geom) for geom in boundary_projected.geometry],
            out_shape=raster.shape,
            transform=src.transform,
            invert=True,
        )
        valid_classes = np.isin(raster, CLASS_IDS)
        valid_mask = inside_boundary & valid_classes
        masked_raster = np.ma.masked_where(~valid_mask, raster)

        valid_pixels = int(valid_mask.sum())
        print(f"Raster dimensions: {src.width} x {src.height}")
        print(f"Raster resolution: {src.res}")
        print(f"Valid classified FCT pixels: {valid_pixels:,}")
        if valid_pixels == 0:
            raise ValueError(f"No valid classified pixels found inside FCT for {year}.")

        bxmin, bymin, bxmax, bymax = boundary_projected.total_bounds
        x_pad = (bxmax - bxmin) * 0.045
        y_pad = (bymax - bymin) * 0.045
        xmin, xmax = bxmin - x_pad, bxmax + x_pad
        ymin, ymax = bymin - y_pad, bymax + y_pad

        fig = plt.figure(figsize=(11.69, 8.27), facecolor="white")

        # A4 landscape: map at left, map furniture in a dedicated right panel.
        ax = fig.add_axes([0.105, 0.19, 0.625, 0.68])
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        left, bottom, right, top = src.bounds
        ax.imshow(
            masked_raster,
            extent=(left, right, bottom, top),
            origin="upper",
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            alpha=LULC_ALPHA,
            zorder=2,
        )

        boundary_projected.boundary.plot(
            ax=ax, color="#111111", linewidth=1.25, zorder=5
        )

        # Geographic coordinate labels only; no graticule/grid lines.
        add_geographic_coordinate_labels(ax, xmin, xmax, ymin, ymax)

        # Neatline around the map frame.
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#17202A")
            spine.set_linewidth(1.35)

        # Scale bar is drawn in map coordinates; north arrow and legend sit beside it.
        add_scale_bar(ax, xmax - xmin)
        add_information_panel(fig, year, xmax - xmin)

        fig.text(
            0.50, 0.955,
            f"LAND USE / LAND COVER MAP OF THE FEDERAL CAPITAL TERRITORY, NIGERIA ({year})",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#17202A",
        )
        fig.text(
            0.50, 0.085,
            "Map projection: WGS 84 / UTM Zone 32N (EPSG:32632)  |  "
            "Frame coordinates: WGS 84 geographic longitude and latitude (EPSG:4326)",
            ha="center", fontsize=7.5,
        )
        fig.text(
            0.50, 0.065,
            "Source: Landsat satellite imagery and FCT administrative boundary.",
            ha="center", fontsize=7,
        )
        fig.text(
            0.50, 0.045,
            "Cartographic production: FCT LULC Research Project",
            ha="center", fontsize=7, style="italic",
        )

        # Outer page neatline.
        fig.add_artist(mpatches.Rectangle(
            (0.025, 0.025), 0.95, 0.95,
            transform=fig.transFigure,
            fill=False, edgecolor="#17202A",
            linewidth=1.2, zorder=100,
        ))

        png_path = OUTPUT_DIR / f"FCT_LULC_Map_{year}.png"
        pdf_path = OUTPUT_DIR / f"FCT_LULC_Map_{year}.pdf"

        fig.savefig(png_path, dpi=DPI, facecolor="white")
        fig.savefig(pdf_path, facecolor="white")
        plt.close(fig)

        print(f"Saved PNG: {png_path}")
        print(f"Saved PDF: {pdf_path}")

    return True


# ---------------------------------------------------------------------
# 6. MAIN EXECUTION
# ---------------------------------------------------------------------

def main():
    print("\n" + "=" * 70)
    print("FCT LULC CARTOGRAPHIC MAP PRODUCTION")
    print("=" * 70)
    print(f"Project directory: {PROJECT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Map CRS: {CRS_EXPECTED}")
    print("Coordinate labels: WGS 84 longitude and latitude")
    print("Internal grid lines: OFF")

    if not PROJECT_DIR.exists():
        raise FileNotFoundError(f"Project folder not found: {PROJECT_DIR}")

    boundary = load_boundary()
    completed = []

    for year in YEARS:
        create_lulc_map(year, boundary)
        completed.append(year)

    print("\n" + "=" * 70)
    print("MAP PRODUCTION COMPLETED")
    print("=" * 70)
    for year in completed:
        print(f"{year}: FCT_LULC_Map_{year}.png and .pdf")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Total maps generated: {len(completed)}")
    print("Formats: PNG (300 DPI) and PDF")
    print("Page size: A4 landscape; basemap disabled")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nMAP PRODUCTION FAILED")
        print("=" * 60)
        print(f"Error: {error}")
        print("Please examine the error before proceeding.")
        sys.exit(1)
