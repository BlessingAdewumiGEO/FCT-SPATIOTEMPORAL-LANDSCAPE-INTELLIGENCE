
from pathlib import Path
from datetime import datetime
import uuid
import os

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt

from rasterio.enums import Resampling
from matplotlib.widgets import Button
from matplotlib.patches import Polygon as PolygonPatch
from matplotlib.patches import Circle as CirclePatch
from shapely.geometry import Polygon, Point


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC"
)

COMPOSITE_DIR = PROJECT_DIR / "Data" / "Composites"

BOUNDARY_FILE = (
    PROJECT_DIR
    / "Data"
    / "FCT_Study_Area_Boundary"
    / "FCT_Study_Area_Boundary.shp"
)

OUTPUT_DIR = PROJECT_DIR / "Data" / "Training Samples"

OUTPUT_FILE = OUTPUT_DIR / "FCT_Reference_Samples.gpkg"

OUTPUT_LAYER = "reference_polygons"


# ============================================================
# 2. LAND-COVER CLASSES
# ============================================================

CLASSES = {
    0: "Built-up",
    1: "Vegetation",
    2: "Water bodies",
    3: "Bare land",
    4: "Wetlands"
}


# ============================================================
# 3. COLLECT SESSION INFORMATION
# ============================================================

print("\n==========================================")
print("FCT LAND COVER REFERENCE DIGITISER")
print("==========================================")

year = int(input(
    "Enter study year (2015, 2020 or 2025): "
))

if year not in [2015, 2020, 2025]:
    raise ValueError("Invalid study year.")

class_id = int(input(
    "\nSelect land-cover class:\n"
    "0 = Built-up\n"
    "1 = Vegetation\n"
    "2 = Water bodies\n"
    "3 = Bare land\n"
    "4 = Wetlands\n"
    "\nEnter class ID: "
))

if class_id not in CLASSES:
    raise ValueError("Invalid class ID.")

class_name = CLASSES[class_id]

reference_date = input(
    "\nEnter Google Earth reference imagery date: "
).strip()

if not reference_date:
    raise ValueError("Reference date cannot be empty.")

confidence = input(
    "\nEnter interpretation confidence "
    "(High, Medium or Low): "
).strip().capitalize()

if confidence not in ["High", "Medium", "Low"]:
    raise ValueError(
        "Confidence must be High, Medium or Low."
    )

print("\n------------------------------------------")
print(f"Year: {year}")
print(f"Class: {class_name}")
print(f"Reference date: {reference_date}")
print(f"Confidence: {confidence}")
print("------------------------------------------")

input("\nPress ENTER to open the digitising map...")


# ============================================================
# 4. CHECK INPUT FILES
# ============================================================

COMPOSITE_FILE = (
    COMPOSITE_DIR
    / f"FCT_Landsat_Composite_{year}.tif"
)

if not COMPOSITE_FILE.exists():
    raise FileNotFoundError(
        f"Composite not found:\n{COMPOSITE_FILE}"
    )

if not BOUNDARY_FILE.exists():
    raise FileNotFoundError(
        f"FCT boundary not found:\n{BOUNDARY_FILE}"
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 5. LOAD LANDSAT COMPOSITE
# ============================================================

with rasterio.open(COMPOSITE_FILE) as src:

    if src.count != 6:
        raise ValueError(
            "Expected six Landsat bands."
        )

    raster_crs = src.crs
    raster_bounds = src.bounds

    scale = min(
        1.0,
        1400 / max(src.width, src.height)
    )

    display_width = max(
        1, int(src.width * scale)
    )

    display_height = max(
        1, int(src.height * scale)
    )

    # Natural colour: Red, Green, Blue.
    rgb = np.stack(
        [
            src.read(
                band,
                out_shape=(display_height, display_width),
                resampling=Resampling.average
            )
            for band in [3, 2, 1]
        ],
        axis=-1
    ).astype(np.float32)


# ============================================================
# 6. APPLY DISPLAY CONTRAST STRETCH
# ============================================================

rgb_display = np.zeros_like(rgb)

for i in range(3):

    band = rgb[:, :, i]
    valid = np.isfinite(band)

    if not np.any(valid):
        raise ValueError(
            "No valid pixels found in the display band."
        )

    lower, upper = np.percentile(
        band[valid],
        [2, 98]
    )

    if upper <= lower:
        upper = lower + 1

    rgb_display[:, :, i] = np.clip(
        (band - lower) / (upper - lower),
        0,
        1
    )


# ============================================================
# 7. LOAD FCT BOUNDARY
# ============================================================

boundary = gpd.read_file(BOUNDARY_FILE)

if boundary.empty:
    raise ValueError("FCT boundary file is empty.")

if boundary.crs is None:
    raise ValueError("FCT boundary CRS is undefined.")

boundary = boundary.to_crs(raster_crs)

study_area = boundary.geometry.union_all()


# ============================================================
# 8. CREATE MAP
# ============================================================

fig, ax = plt.subplots(figsize=(13, 9))

plt.subplots_adjust(bottom=0.19)

extent = [
    raster_bounds.left,
    raster_bounds.right,
    raster_bounds.bottom,
    raster_bounds.top
]

ax.imshow(
    rgb_display,
    extent=extent,
    origin="upper"
)

boundary.boundary.plot(
    ax=ax,
    color="red",
    linewidth=1.2
)

ax.set_title(
    f"FCT Reference Digitising | {year} | {class_name}",
    fontsize=12
)

ax.set_xlabel("Easting (m)")
ax.set_ylabel("Northing (m)")

ax.ticklabel_format(
    style="plain",
    axis="both",
    useOffset=False
)


# ============================================================
# 9. SESSION STORAGE
# ============================================================

pending_records = []
saved_count = 0
completed_artists = []

active_mode = "Circle"

polygon_vertices = []
circle_start = None
circle_preview = None
polygon_preview = None


# ============================================================
# 10. STATUS DISPLAY
# ============================================================

status_text = ax.text(
    0.02,
    0.02,
    "Mode: Circle | Unsaved samples: 0",
    transform=ax.transAxes,
    fontsize=10,
    color="blue",
    bbox={
        "facecolor": "white",
        "alpha": 0.85,
        "edgecolor": "gray"
    }
)


def update_status():

    status_text.set_text(
        f"Mode: {active_mode} | "
        f"Unsaved samples: {len(pending_records)} | "
        f"Saved: {saved_count}"
    )

    fig.canvas.draw_idle()


# ============================================================
# 11. ADD A COMPLETED SAMPLE
# ============================================================

def add_sample(geometry):

    if geometry.is_empty or not geometry.is_valid:
        print("Sample rejected: invalid geometry.")
        return

    if geometry.area <= 0:
        print("Sample rejected: zero area.")
        return

    if not study_area.covers(geometry):
        print(
            "Sample rejected: it extends outside "
            "the FCT boundary."
        )
        return

    record = {
        "Polygon_ID": str(uuid.uuid4()),
        "Year": year,
        "Class_ID": class_id,
        "Class_Name": class_name,
        "Sample_Type": "Unassigned",
        "Source": "Google Earth Pro",
        "Reference_Date": reference_date,
        "Confidence": confidence,
        "Area_m2": float(geometry.area),
        "Digitised_At": datetime.now().isoformat(
            timespec="seconds"
        ),
        "geometry": geometry
    }

    pending_records.append(record)

    # Keep the completed sample visible.
    patch = PolygonPatch(
        np.asarray(geometry.exterior.coords),
        closed=True,
        fill=False,
        edgecolor="yellow",
        linewidth=1.8
    )

    ax.add_patch(patch)
    completed_artists.append(patch)

    update_status()

    print(
        f"Sample {saved_count + len(pending_records)} "
        "completed successfully."
    )


# ============================================================
# 12. POLYGON DRAWING
# ============================================================

def finish_polygon():

    global polygon_vertices

    if len(polygon_vertices) < 3:
        print("Polygon rejected: at least 3 vertices required.")
        polygon_vertices = []
        update_status()
        return

    geometry = Polygon(polygon_vertices)

    polygon_vertices = []

    if not geometry.is_valid:
        print(
            "Polygon rejected: invalid shape. "
            "Draw it again."
        )
        update_status()
        return

    add_sample(geometry)


def clear_polygon_preview():

    global polygon_preview

    if polygon_preview is not None:
        polygon_preview.remove()
        polygon_preview = None


def update_polygon_preview():

    global polygon_preview

    clear_polygon_preview()

    if polygon_vertices:

        points = np.asarray(polygon_vertices)

        polygon_preview, = ax.plot(
            points[:, 0],
            points[:, 1],
            color="cyan",
            linewidth=1.5,
            marker="o",
            markersize=4
        )


# ============================================================
# 13. CIRCLE DRAWING
# ============================================================

def clear_circle_preview():

    global circle_preview

    if circle_preview is not None:
        circle_preview.remove()
        circle_preview = None


def create_circle_preview(center, radius):

    global circle_preview

    clear_circle_preview()

    circle_preview = CirclePatch(
        center,
        radius,
        fill=False,
        edgecolor="cyan",
        linewidth=1.8
    )

    ax.add_patch(circle_preview)


# ============================================================
# 14. MOUSE EVENT: START DRAWING
# ============================================================

def on_mouse_press(event):

    global circle_start
    global polygon_vertices

    if event.inaxes != ax or event.button != 1:
        return

    if event.xdata is None or event.ydata is None:
        return

    if active_mode == "Circle":

        circle_start = (
            event.xdata,
            event.ydata
        )

    elif active_mode == "Polygon":

        if event.dblclick:

            # Avoid adding the same double-click point twice.
            if polygon_vertices:

                last_x, last_y = polygon_vertices[-1]

                distance = np.hypot(
                    event.xdata - last_x,
                    event.ydata - last_y
                )

                if distance > 0.01:
                    polygon_vertices.append(
                        (event.xdata, event.ydata)
                    )

            finish_polygon()

        else:

            polygon_vertices.append(
                (event.xdata, event.ydata)
            )

            update_polygon_preview()


# ============================================================
# 15. MOUSE EVENT: UPDATE DRAWING
# ============================================================

def on_mouse_motion(event):

    if event.inaxes != ax:
        return

    if event.xdata is None or event.ydata is None:
        return

    if active_mode == "Circle" and circle_start is not None:

        radius = np.hypot(
            event.xdata - circle_start[0],
            event.ydata - circle_start[1]
        )

        if radius > 0:
            create_circle_preview(
                circle_start,
                radius
            )

    elif active_mode == "Polygon" and polygon_vertices:

        clear_polygon_preview()

        points = np.asarray(
            polygon_vertices
            + [(event.xdata, event.ydata)]
        )

        global polygon_preview

        polygon_preview, = ax.plot(
            points[:, 0],
            points[:, 1],
            color="cyan",
            linewidth=1.5,
            marker="o",
            markersize=4
        )

    fig.canvas.draw_idle()


# ============================================================
# 16. MOUSE EVENT: FINISH CIRCLE
# ============================================================

def on_mouse_release(event):

    global circle_start

    if active_mode != "Circle":
        return

    if circle_start is None:
        return

    if event.inaxes != ax or event.xdata is None:
        clear_circle_preview()
        circle_start = None
        fig.canvas.draw_idle()
        return

    radius = np.hypot(
        event.xdata - circle_start[0],
        event.ydata - circle_start[1]
    )

    center = circle_start

    circle_start = None

    clear_circle_preview()

    if radius < 5:
        print(
            "Circle rejected: radius is too small. "
            "Drag farther to create a sample."
        )
        fig.canvas.draw_idle()
        return

    # Circle is represented by a polygon geometry
    # for storage in the GeoPackage.
    geometry = Point(center).buffer(
        radius,
        quad_segs=32
    )

    add_sample(geometry)


# ============================================================
# 17. CHANGE DRAWING MODE
# ============================================================

def select_circle(event):

    global active_mode
    global polygon_vertices
    global circle_start

    active_mode = "Circle"

    polygon_vertices = []
    circle_start = None

    clear_polygon_preview()
    clear_circle_preview()

    update_status()

    print("Circle mode active: click and drag.")


def select_polygon(event):

    global active_mode
    global polygon_vertices
    global circle_start

    active_mode = "Polygon"

    polygon_vertices = []
    circle_start = None

    clear_polygon_preview()
    clear_circle_preview()

    update_status()

    print(
        "Polygon mode active: click to add vertices; "
        "double-click to complete."
    )


# ============================================================
# 18. UNDO LAST UNSAVED SAMPLE
# ============================================================

def undo_last(event):

    if not pending_records:

        print("There are no unsaved samples to undo.")
        return

    pending_records.pop()

    artist = completed_artists.pop()
    artist.remove()

    update_status()

    print("Last unsaved sample removed.")


# ============================================================
# 19. SAVE ALL SAMPLES
# ============================================================

def save_all(event=None):

    global saved_count

    if not pending_records:

        print("There are no new samples to save.")
        return

    new_data = gpd.GeoDataFrame(
        pending_records.copy(),
        geometry="geometry",
        crs=raster_crs
    )

    if OUTPUT_FILE.exists():

        existing_data = gpd.read_file(
            OUTPUT_FILE,
            layer=OUTPUT_LAYER
        )

        combined_data = gpd.GeoDataFrame(
            pd.concat(
                [existing_data, new_data],
                ignore_index=True
            ),
            geometry="geometry",
            crs=raster_crs
        )

    else:

        combined_data = new_data

    temporary_file = (
        OUTPUT_DIR / "FCT_Reference_Samples_temp.gpkg"
    )

    for suffix in ["", "-wal", "-shm"]:

        old_file = Path(str(temporary_file) + suffix)

        if old_file.exists():
            old_file.unlink()

    combined_data.to_file(
        temporary_file,
        layer=OUTPUT_LAYER,
        driver="GPKG",
        index=False
    )

    os.replace(
        temporary_file,
        OUTPUT_FILE
    )

    saved_now = len(pending_records)

    saved_count += saved_now
    pending_records.clear()

    update_status()

    print(
        f"\nSuccessfully saved {saved_now} sample(s)."
    )

    print(f"Output: {OUTPUT_FILE}")


# ============================================================
# 20. CREATE THE CONTROL BUTTONS
# ============================================================

circle_ax = fig.add_axes([0.12, 0.055, 0.14, 0.065])
polygon_ax = fig.add_axes([0.29, 0.055, 0.14, 0.065])
undo_ax = fig.add_axes([0.46, 0.055, 0.14, 0.065])
save_ax = fig.add_axes([0.63, 0.055, 0.14, 0.065])

circle_button = Button(
    circle_ax,
    "CIRCLE"
)

polygon_button = Button(
    polygon_ax,
    "POLYGON"
)

undo_button = Button(
    undo_ax,
    "UNDO LAST"
)

save_button = Button(
    save_ax,
    "SAVE ALL"
)

circle_button.on_clicked(select_circle)
polygon_button.on_clicked(select_polygon)
undo_button.on_clicked(undo_last)
save_button.on_clicked(save_all)


# ============================================================
# 21. CONNECT MOUSE EVENTS
# ============================================================

fig.canvas.mpl_connect(
    "button_press_event",
    on_mouse_press
)

fig.canvas.mpl_connect(
    "motion_notify_event",
    on_mouse_motion
)

fig.canvas.mpl_connect(
    "button_release_event",
    on_mouse_release
)


# ============================================================
# 22. SAVE REMAINING SAMPLES WHEN MAP CLOSES
# ============================================================

def close_event(event):

    if pending_records:

        print("\nSaving remaining unsaved samples...")

        save_all()


fig.canvas.mpl_connect(
    "close_event",
    close_event
)


# ============================================================
# 23. START DIGITISING
# ============================================================

print("\n==========================================")
print("DIGITISING INSTRUCTIONS")
print("==========================================")
print("CIRCLE:")
print("  Click and drag to create a circular sample.")
print("")
print("POLYGON:")
print("  Click to place vertices.")
print("  Double-click to complete the polygon.")
print("")
print("UNDO LAST:")
print("  Removes the last completed unsaved sample.")
print("")
print("SAVE ALL:")
print("  Saves all completed samples.")
print("")
print("Completed samples remain visible on the map.")
print("Circle mode is active by default.")
print("==========================================")

plt.show()


print("\n==========================================")
print("DIGITISING SESSION FINISHED")
print("==========================================")
print(f"Year: {year}")
print(f"Class: {class_name}")
print(f"Samples saved in this session: {saved_count}")
print(f"Output file: {OUTPUT_FILE}")
