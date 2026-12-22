
from pathlib import Path
import geopandas as gpd

sample_file = Path(
    r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC\Data\Training Samples\FCT_Reference_Samples.gpkg"
)

samples = gpd.read_file(
    sample_file,
    layer="reference_polygons"
)

missing_ids = samples[samples["Polygon_ID"].isna()].copy()

print("\nMISSING POLYGON ID INVESTIGATION")
print("=" * 55)

print("Records with missing IDs:", len(missing_ids))

# Check whether their geometries are identical
print(
    "Unique geometries among missing-ID records:",
    missing_ids.geometry.to_wkb().nunique()
)

# Check whether all their non-geometry attributes are identical
attribute_columns = [
    column for column in missing_ids.columns
    if column != "geometry"
]

print(
    "Unique attribute combinations:",
    len(missing_ids[attribute_columns].drop_duplicates())
)

print("\nGEOMETRY COMPARISON")
print(
    "Unique geometry areas:",
    missing_ids.geometry.area.nunique()
)

print("\nCHECK COMPLETED")
