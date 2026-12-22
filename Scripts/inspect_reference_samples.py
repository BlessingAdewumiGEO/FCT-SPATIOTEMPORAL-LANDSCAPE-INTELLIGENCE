
import geopandas as gpd
from pathlib import Path

# Project file
sample_file = Path(
    r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC\Data\Training Samples\FCT_Reference_Samples.gpkg"
)

# Read the reference samples
samples = gpd.read_file(sample_file, layer="reference_polygons")

print("\nREFERENCE SAMPLE INSPECTION")
print("=" * 45)

# General information
print(f"Total samples: {len(samples)}")
print(f"Coordinate Reference System: {samples.crs}")
print(f"Geometry types: {samples.geom_type.unique()}")

# Samples by year and class
print("\nSAMPLES BY YEAR AND LAND-COVER CLASS")
print(
    samples.pivot_table(
        index="Class_Name",
        columns="Year",
        values="Polygon_ID",
        aggfunc="count",
        fill_value=0
    )
)

# Check for missing values
print("\nMISSING VALUES")
print(samples[
    ["Year", "Class_ID", "Class_Name", "Reference_Date", "Confidence"]
].isnull().sum())

# Check geometry quality
print("\nGEOMETRY QUALITY")
print(f"Empty geometries: {samples.geometry.is_empty.sum()}")
print(f"Invalid geometries: {(~samples.geometry.is_valid).sum()}")

# Check expected classes and years
print("\nYEARS PRESENT:", sorted(samples["Year"].unique()))
print("CLASS IDs PRESENT:", sorted(samples["Class_ID"].unique()))

print("\nINSPECTION COMPLETED")
