from pathlib import Path
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from shapely.geometry import mapping
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

# ==========================================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================================

PROJECT_DIR = Path(r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC")

VALIDATION_FILE = (
    PROJECT_DIR
    / "Data"
    / "Training Samples"
    / "FCT_Validation_Samples.gpkg"
)

CLASSIFIED_DIR = PROJECT_DIR / "Classified Maps"
OUTPUT_DIR = PROJECT_DIR / "Accuracy Assessment"

YEARS = [2015, 2020, 2025]

CLASS_NAMES = {
    0: "Built-up",
    1: "Vegetation",
    2: "Water bodies",
    3: "Bare land",
    4: "Wetlands",
}

CLASS_IDS = list(CLASS_NAMES.keys())
NODATA_VALUE = 255

# Must match the extraction rule used during model-data preparation.
ALL_TOUCHED = True

# ==========================================================
# 2. VALIDATE INPUTS
# ==========================================================

def validate_inputs():
    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(
            f"Validation GeoPackage not found:\n{VALIDATION_FILE}"
        )

    if not CLASSIFIED_DIR.exists():
        raise FileNotFoundError(
            f"Classified Maps folder not found:\n{CLASSIFIED_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    required_fields = {"Year", "Class_ID", "Polygon_ID"}

    validation = gpd.read_file(VALIDATION_FILE)

    missing_fields = required_fields.difference(validation.columns)
    if missing_fields:
        raise ValueError(
            f"Validation GeoPackage is missing fields: "
            f"{sorted(missing_fields)}"
        )

    if validation.crs is None:
        raise ValueError("Validation samples have no defined CRS.")

    validation = validation.copy()
    validation["Year"] = pd.to_numeric(
        validation["Year"], errors="raise"
    ).astype(int)
    validation["Class_ID"] = pd.to_numeric(
        validation["Class_ID"], errors="raise"
    ).astype(int)

    if validation["Polygon_ID"].isna().any():
        raise ValueError(
            "Some validation polygons have missing Polygon_ID values."
        )

    if validation.geometry.isna().any():
        raise ValueError("Some validation geometries are missing.")

    if validation.geometry.is_empty.any():
        raise ValueError("Some validation geometries are empty.")

    invalid_classes = sorted(
        set(validation["Class_ID"].unique()) - set(CLASS_IDS)
    )
    if invalid_classes:
        raise ValueError(
            f"Unexpected validation class IDs: {invalid_classes}"
        )

    invalid_years = sorted(
        set(validation["Year"].unique()) - set(YEARS)
    )
    if invalid_years:
        raise ValueError(
            f"Unexpected years in validation data: {invalid_years}"
        )

    expected_maps = {
        year: CLASSIFIED_DIR / f"FCT_LULC_Classification_{year}.tif"
        for year in YEARS
    }

    for year, raster_path in expected_maps.items():
        if not raster_path.exists():
            raise FileNotFoundError(
                f"Classified raster for {year} not found:\n{raster_path}"
            )

    return validation, expected_maps


# ==========================================================
# 3. PREDICT ONE CLASS PER VALIDATION POLYGON
# ==========================================================

def majority_class_for_polygon(class_raster, geometry):
    """
    Extract classified pixels intersecting one validation polygon.
    The modal (most frequent) valid class becomes the polygon prediction.

    This produces a polygon-level assessment, consistent with the
    polygon-level reference labels used to prepare the validation data.
    """

    try:
        extracted, _ = mask(
            class_raster,
            [mapping(geometry)],
            crop=True,
            all_touched=ALL_TOUCHED,
            filled=False,
        )
    except ValueError as error:
        if "do not overlap" in str(error).lower():
            return None, 0
        raise

    values = np.asarray(extracted[0].compressed())

    if values.size == 0:
        return None, 0

    # Exclude NoData and any unexpected values.
    valid = np.isin(values, CLASS_IDS)
    values = values[valid]

    if values.size == 0:
        return None, 0

    counts = np.bincount(values.astype(np.int64), minlength=256)
    class_counts = counts[CLASS_IDS]

    # np.argmax gives a deterministic lower-class-ID tie break.
    predicted_class = CLASS_IDS[int(np.argmax(class_counts))]

    return predicted_class, int(values.size)


# ==========================================================
# 4. ACCURACY METRICS AND OUTPUTS
# ==========================================================

def assess_year(year, validation, raster_path):
    print(f"\n{'=' * 65}")
    print(f"ACCURACY ASSESSMENT: {year}")
    print(f"{'=' * 65}")
    print(f"Classified raster: {raster_path.name}")

    year_samples = validation[
        validation["Year"] == year
    ].copy()

    if year_samples.empty:
        raise ValueError(
            f"No validation polygons are available for {year}."
        )

    records = []
    skipped = []

    with rasterio.open(raster_path) as classified:
        if classified.count != 1:
            raise ValueError(
                f"{raster_path.name} must contain exactly one band."
            )

        if classified.crs is None:
            raise ValueError(
                f"{raster_path.name} has no defined CRS."
            )

        if classified.dtypes[0] not in ("uint8", "uint16", "int16", "int32"):
            warnings.warn(
                f"Unexpected classification data type: "
                f"{classified.dtypes[0]}"
            )

        # Check that the raster contains only the expected class IDs
        # plus the designated NoData value.
        raster_classes = set()
        for _, window in classified.block_windows(1):
            block = classified.read(1, window=window, masked=True)
            if block.count():
                raster_classes.update(
                    np.unique(block.compressed()).astype(int).tolist()
                )

        unexpected = raster_classes.difference(
            set(CLASS_IDS + [NODATA_VALUE])
        )
        if unexpected:
            raise ValueError(
                f"Unexpected values in {year} classification: "
                f"{sorted(unexpected)}"
            )

        if year_samples.crs != classified.crs:
            print(
                "Reprojecting validation polygons to the classified "
                "raster CRS..."
            )
            year_samples = year_samples.to_crs(classified.crs)

        for _, row in year_samples.iterrows():
            polygon_id = str(row["Polygon_ID"])
            reference_class = int(row["Class_ID"])

            if row.geometry is None or row.geometry.is_empty:
                skipped.append({
                    "Year": year,
                    "Polygon_ID": polygon_id,
                    "Reference_Class_ID": reference_class,
                    "Reason": "Missing or empty geometry",
                })
                continue

            predicted_class, valid_pixel_count = majority_class_for_polygon(
                classified,
                row.geometry,
            )

            if predicted_class is None:
                skipped.append({
                    "Year": year,
                    "Polygon_ID": polygon_id,
                    "Reference_Class_ID": reference_class,
                    "Reason": "No valid classified pixels in polygon",
                })
                continue

            records.append({
                "Year": year,
                "Polygon_ID": polygon_id,
                "Reference_Class_ID": reference_class,
                "Reference_Class": CLASS_NAMES[reference_class],
                "Predicted_Class_ID": predicted_class,
                "Predicted_Class": CLASS_NAMES[predicted_class],
                "Valid_Classified_Pixels": valid_pixel_count,
                "Correct": reference_class == predicted_class,
            })

    if not records:
        raise ValueError(
            f"No usable validation polygons remained for {year}."
        )

    results = pd.DataFrame(records)
    y_true = results["Reference_Class_ID"].to_numpy(dtype=int)
    y_pred = results["Predicted_Class_ID"].to_numpy(dtype=int)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_IDS,
    )

    overall_accuracy = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(
        y_true,
        y_pred,
        labels=CLASS_IDS,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_IDS,
        zero_division=0,
    )

    # Rows are reference classes; columns are predicted classes.
    confusion_df = pd.DataFrame(
        matrix,
        index=[f"Reference_{CLASS_NAMES[c]}" for c in CLASS_IDS],
        columns=[f"Predicted_{CLASS_NAMES[c]}" for c in CLASS_IDS],
    )
    confusion_df.index.name = "Reference / Predicted"
    confusion_df.to_csv(
        OUTPUT_DIR / f"FCT_Confusion_Matrix_{year}.csv",
        encoding="utf-8-sig",
    )

    class_metrics = pd.DataFrame({
        "Year": year,
        "Class_ID": CLASS_IDS,
        "Class_Name": [CLASS_NAMES[c] for c in CLASS_IDS],
        "Producer_Accuracy": recall,
        "User_Accuracy": precision,
        "F1_Score": f1,
        "Reference_Support": support.astype(int),
    })

    class_metrics.to_csv(
        OUTPUT_DIR / f"FCT_Class_Accuracy_{year}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    results.to_csv(
        OUTPUT_DIR / f"FCT_Validation_Polygon_Results_{year}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if skipped:
        pd.DataFrame(skipped).to_csv(
            OUTPUT_DIR / f"FCT_Skipped_Validation_Polygons_{year}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    summary = {
        "Year": year,
        "Validation_Polygons_Available": len(year_samples),
        "Validation_Polygons_Assessed": len(results),
        "Validation_Polygons_Skipped": len(skipped),
        "Overall_Accuracy": overall_accuracy,
        "Kappa": kappa,
        "Macro_F1": float(np.mean(f1)),
        "Weighted_F1": float(
            np.average(f1, weights=support)
        ) if support.sum() else 0.0,
    }

    print(f"Validation polygons available: {len(year_samples)}")
    print(f"Polygons assessed: {len(results)}")
    print(f"Polygons skipped: {len(skipped)}")
    print(f"Overall accuracy: {overall_accuracy:.4f}")
    print(f"Kappa coefficient: {kappa:.4f}")
    print("\nPer-class accuracy:")
    print(
        class_metrics.to_string(
            index=False,
            formatters={
                "Producer_Accuracy": "{:.4f}".format,
                "User_Accuracy": "{:.4f}".format,
                "F1_Score": "{:.4f}".format,
            },
        )
    )
    print("\nConfusion matrix (rows=reference, columns=predicted):")
    print(confusion_df)

    return summary, class_metrics


# ==========================================================
# 5. RUN ALL YEARS
# ==========================================================

def main():
    print("FCT LAND USE / LAND COVER ACCURACY ASSESSMENT")
    print("=" * 65)

    validation, classified_files = validate_inputs()

    print(f"Validation file: {VALIDATION_FILE}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Validation polygons loaded: {len(validation)}")

    summaries = []
    all_class_metrics = []

    for year in YEARS:
        summary, class_metrics = assess_year(
            year,
            validation,
            classified_files[year],
        )
        summaries.append(summary)
        all_class_metrics.append(class_metrics)

    summary_df = pd.DataFrame(summaries)
    class_metrics_df = pd.concat(
        all_class_metrics,
        ignore_index=True,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "FCT_Overall_Accuracy_Summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    class_metrics_df.to_csv(
        OUTPUT_DIR / "FCT_Class_Accuracy_All_Years.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 65)
    print("ACCURACY ASSESSMENT COMPLETED")
    print("=" * 65)
    print(summary_df.to_string(index=False))
    print(f"\nAll accuracy outputs saved to:\n{OUTPUT_DIR}")
    print(
        "\nInterpretation note: these are polygon-level accuracy "
        "estimates based on the majority classified pixel within each "
        "validation polygon. Spatial autocorrelation and possible "
        "shared pixel support between nearby training and validation "
        "polygons must be considered when interpreting the results."
    )


if __name__ == "__main__":
    main()
