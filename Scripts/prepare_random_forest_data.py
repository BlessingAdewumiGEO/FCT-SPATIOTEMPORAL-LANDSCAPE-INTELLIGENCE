from pathlib import Path
from uuid import uuid4
from datetime import datetime
import math
import shutil
import tempfile
import os

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.mask import mask
from shapely.geometry import mapping


# ==========================================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================================

PROJECT_DIR = Path(
    r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC"
)

SAMPLE_DIR = PROJECT_DIR / "Data" / "Training Samples"
COMPOSITE_DIR = PROJECT_DIR / "Data" / "Composites"

REFERENCE_FILE = SAMPLE_DIR / "FCT_Reference_Samples.gpkg"

CLEAN_FILE = SAMPLE_DIR / "FCT_Cleaned_Reference_Samples.gpkg"
TRAIN_FILE = SAMPLE_DIR / "FCT_Training_Samples.gpkg"
VALIDATION_FILE = SAMPLE_DIR / "FCT_Validation_Samples.gpkg"

YEARS = [2015, 2020, 2025]

CLASS_NAMES = {
    0: "Built-up",
    1: "Vegetation",
    2: "Water bodies",
    3: "Bare land",
    4: "Wetlands",
}

BAND_NAMES = [
    "Blue",
    "Green",
    "Red",
    "NIR",
    "SWIR1",
    "SWIR2",
]

VALIDATION_RATIO = 0.30
RANDOM_SEED = 42

# Use all_touched=True consistently for every polygon.
ALL_TOUCHED = True


# ==========================================================
# 2. CHECK INPUT FILES AND RASTER CONSISTENCY
# ==========================================================

def check_input_files():

    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(
            f"Reference samples not found: {REFERENCE_FILE}"
        )

    if not SAMPLE_DIR.exists():
        raise FileNotFoundError(
            f"Training Samples directory not found: {SAMPLE_DIR}"
        )

    raster_files = {}

    for year in YEARS:

        raster_file = (
            COMPOSITE_DIR /
            f"FCT_Landsat_Composite_{year}.tif"
        )

        if not raster_file.exists():
            raise FileNotFoundError(
                f"Composite not found for {year}: {raster_file}"
            )

        raster_files[year] = raster_file

    return raster_files


def check_raster_metadata(raster_files, sample_crs):

    reference_metadata = None

    for year in YEARS:

        with rasterio.open(raster_files[year]) as source:

            if source.count != len(BAND_NAMES):
                raise ValueError(
                    f"{year} composite contains {source.count} bands; "
                    f"{len(BAND_NAMES)} are required."
                )

            if source.crs is None:
                raise ValueError(
                    f"{year} composite has no CRS."
                )

            if source.crs != sample_crs:
                raise ValueError(
                    f"CRS mismatch for {year}: "
                    f"raster={source.crs}, samples={sample_crs}."
                )

            if source.width <= 0 or source.height <= 0:
                raise ValueError(
                    f"Invalid raster dimensions for {year}."
                )

            metadata = {
                "crs": source.crs,
                "transform": source.transform,
                "width": source.width,
                "height": source.height,
                "bounds": source.bounds,
                "resolution": source.res,
            }

            if reference_metadata is None:

                reference_metadata = metadata

            else:

                for key in (
                    "crs",
                    "transform",
                    "width",
                    "height",
                    "bounds",
                    "resolution",
                ):

                    if metadata[key] != reference_metadata[key]:

                        raise ValueError(
                            f"Raster alignment mismatch in {year}: "
                            f"{key} differs from other composites."
                        )

    print("All three composites have matching grid metadata.")
    print("CRS:", reference_metadata["crs"])

    print(
        "Raster dimensions:",
        reference_metadata["width"],
        "x",
        reference_metadata["height"]
    )

    print("Resolution:", reference_metadata["resolution"])


# ==========================================================
# 3. LOAD AND CLEAN REFERENCE SAMPLES
# ==========================================================

def load_and_clean_samples():

    print("\nLOADING REFERENCE SAMPLES")
    print("=" * 60)

    samples = gpd.read_file(
        REFERENCE_FILE,
        layer="reference_polygons"
    )

    original_count = len(samples)

    required_columns = [
        "Polygon_ID",
        "Year",
        "Class_ID",
        "Class_Name",
        "Reference_Date",
        "Confidence",
    ]

    for column in required_columns:

        if column not in samples.columns:

            raise ValueError(
                f"Required column missing: {column}"
            )

    if samples.crs is None:
        raise ValueError("Reference samples have no CRS.")

    if (
        samples.geometry.isna().any()
        or samples.geometry.is_empty.any()
    ):

        raise ValueError(
            "Missing or empty geometries detected."
        )

    if not samples.geometry.is_valid.all():

        raise ValueError(
            "Invalid geometries detected."
        )

    if samples[
        ["Year", "Class_ID", "Class_Name"]
    ].isnull().any().any():

        raise ValueError(
            "Missing year or class information."
        )

    # Work on a copy. The original GeoPackage remains unchanged.

    samples = samples.copy()

    samples["Year"] = samples["Year"].astype(int)

    samples["Class_ID"] = (
        samples["Class_ID"].astype(int)
    )

    samples["Class_Name"] = (
        samples["Class_Name"].astype(str)
    )

    samples["Polygon_ID"] = (
        samples["Polygon_ID"].astype(object)
    )

    # Check expected years.

    if set(samples["Year"].unique()) != set(YEARS):

        raise ValueError(
            f"Unexpected study years: "
            f"{sorted(samples['Year'].unique())}"
        )

    # Check expected classes.

    if set(samples["Class_ID"].unique()) != set(CLASS_NAMES):

        raise ValueError(
            "Unexpected or missing class IDs. "
            f"Found: {sorted(samples['Class_ID'].unique())}"
        )

    # Check class names against class IDs.

    for class_id, class_name in CLASS_NAMES.items():

        wrong_names = samples.loc[
            samples["Class_ID"] == class_id,
            "Class_Name"
        ].ne(class_name)

        if wrong_names.any():

            raise ValueError(
                f"Class_Name does not match Class_ID "
                f"{class_id} ({class_name})."
            )

    # Check existing non-null Polygon_ID values.

    existing_ids = samples.loc[
        samples["Polygon_ID"].notna(),
        "Polygon_ID"
    ].astype(str)

    if existing_ids.duplicated().any():

        duplicates = (
            existing_ids[
                existing_ids.duplicated()
            ].unique().tolist()
        )

        raise ValueError(
            "Duplicate non-missing Polygon_ID values detected: "
            f"{duplicates[:10]}"
        )

    # Identify records with missing Polygon_ID values.

    missing_id_rows = samples[
        samples["Polygon_ID"].isna()
    ].copy()

    rows_to_remove = []

    # Remove repeated geometries only among missing-ID records.

    if not missing_id_rows.empty:

        geometry_groups = {}

        for index, geometry in missing_id_rows.geometry.items():

            geometry_key = geometry.wkb

            geometry_groups.setdefault(
                geometry_key, []
            ).append(index)

        for indices in geometry_groups.values():

            if len(indices) <= 1:
                continue

            group = samples.loc[indices]

            # Do not remove geometries with conflicting labels.

            if (
                group["Year"].nunique() > 1
                or group["Class_ID"].nunique() > 1
            ):

                raise ValueError(
                    "Identical geometries have conflicting "
                    "year or class labels. Manual review required."
                )

            # Keep one copy and remove the remaining duplicates.

            rows_to_remove.extend(indices[1:])

    if rows_to_remove:

        samples = samples.drop(
            index=rows_to_remove
        ).copy()

    print(
        "Repeated missing-ID records excluded:",
        len(rows_to_remove)
    )

    # Generate unique IDs for remaining missing records.

    missing_mask = samples["Polygon_ID"].isna()

    for index in samples.index[missing_mask]:

        samples.at[index, "Polygon_ID"] = str(uuid4())

    samples["Polygon_ID"] = (
        samples["Polygon_ID"].astype(str)
    )

    if samples["Polygon_ID"].duplicated().any():

        raise ValueError(
            "Polygon_ID values are not unique after cleaning."
        )

    expected_count = original_count - len(rows_to_remove)

    if len(samples) != expected_count:

        raise RuntimeError(
            "Unexpected record count after duplicate removal."
        )

    print(f"Original records: {original_count}")

    print(f"Clean reference records: {len(samples)}")

    print(
        f"Records excluded: "
        f"{original_count - len(samples)}"
    )

    return samples


# ==========================================================
# 4. CREATE STRATIFIED 70:30 POLYGON SPLIT
# ==========================================================

def split_reference_samples(samples):

    print("\nSPLITTING REFERENCE POLYGONS")
    print("=" * 60)

    rng = np.random.default_rng(RANDOM_SEED)

    training_indices = []
    validation_indices = []

    for (year, class_id), group in samples.groupby(
        ["Year", "Class_ID"],
        sort=True
    ):

        indices = group.index.to_numpy()

        if len(indices) < 2:

            raise ValueError(
                f"Insufficient polygons for "
                f"{year}, class {class_id}."
            )

        shuffled = rng.permutation(indices)

        validation_count = math.ceil(
            len(shuffled) * VALIDATION_RATIO
        )

        # Ensure at least one polygon in each subset.

        validation_count = max(
            1,
            min(
                validation_count,
                len(shuffled) - 1
            )
        )

        validation_indices.extend(
            shuffled[:validation_count]
        )

        training_indices.extend(
            shuffled[validation_count:]
        )

    training = samples.loc[
        training_indices
    ].copy()

    validation = samples.loc[
        validation_indices
    ].copy()

    training["Split"] = "Training"

    validation["Split"] = "Validation"

    # Check polygon-level separation.

    train_ids = set(training["Polygon_ID"])

    validation_ids = set(validation["Polygon_ID"])

    if train_ids.intersection(validation_ids):

        raise ValueError(
            "Polygon overlap between training and validation."
        )

    if len(training) + len(validation) != len(samples):

        raise ValueError(
            "Some reference polygons were not allocated."
        )

    print(f"Training polygons: {len(training)}")

    print(f"Validation polygons: {len(validation)}")

    print("\nSplit counts by year and class:")

    for year in YEARS:

        for class_id, class_name in CLASS_NAMES.items():

            train_count = len(
                training[
                    (training["Year"] == year)
                    & (training["Class_ID"] == class_id)
                ]
            )

            validation_count = len(
                validation[
                    (validation["Year"] == year)
                    & (validation["Class_ID"] == class_id)
                ]
            )

            print(
                f"{year} | {class_id} {class_name}: "
                f"training={train_count}, "
                f"validation={validation_count}"
            )

    return training, validation


# ==========================================================
# 5. EXTRACT SPECTRAL FEATURES FROM EACH POLYGON
# ==========================================================

def extract_polygon_features(source, geometry):

    """
    Extract the median value of each of the six spectral bands.

    all_touched=True ensures that small polygons can select
    Landsat pixels even when their centres fall outside them.
    """

    try:

        raster_data, _ = mask(
            source,
            [mapping(geometry)],
            crop=True,
            all_touched=ALL_TOUCHED,
            filled=False
        )

    except ValueError as error:

        # Handle polygons outside the raster extent.

        if "do not overlap" in str(error).lower():

            return None

        raise

    if raster_data.shape[0] != len(BAND_NAMES):

        raise ValueError(
            "Extraction did not return exactly six bands."
        )

    # Identify pixels valid across all six bands.

    band_masks = np.ma.getmaskarray(raster_data)

    valid_pixels = (
        np.all(~band_masks, axis=0)
        & np.all(
            np.isfinite(raster_data.data),
            axis=0
        )
    )

    if not np.any(valid_pixels):

        return None

    pixel_values = raster_data.data[:, valid_pixels]

    # Calculate median spectral value for each band.

    features = np.median(
        pixel_values,
        axis=1
    )

    if features.shape != (len(BAND_NAMES),):

        raise ValueError(
            "Unexpected spectral feature dimensions."
        )

    if not np.all(np.isfinite(features)):

        return None

    return features


# ==========================================================
# 6. PREPARE MODEL DATA FOR EACH YEAR
# ==========================================================

def prepare_year_data(
    year,
    training,
    validation,
    raster_file,
    stage_dir
):

    print(f"\nProcessing {year}...")

    year_train = training[
        training["Year"] == year
    ]

    year_validation = validation[
        validation["Year"] == year
    ]

    with rasterio.open(raster_file) as source:

        def prepare_group(group, group_name):

            feature_rows = []
            labels = []
            polygon_ids = []
            skipped_ids = []

            for _, row in group.iterrows():

                features = extract_polygon_features(
                    source,
                    row.geometry
                )

                if features is None:

                    skipped_ids.append(
                        str(row["Polygon_ID"])
                    )

                    continue

                feature_rows.append(features)

                labels.append(
                    int(row["Class_ID"])
                )

                polygon_ids.append(
                    str(row["Polygon_ID"])
                )

            if not feature_rows:

                raise ValueError(
                    f"No usable spectral observations for "
                    f"{year} {group_name}."
                )

            X = np.asarray(
                feature_rows,
                dtype=np.float64
            )

            y = np.asarray(
                labels,
                dtype=np.int64
            )

            ids = np.asarray(
                polygon_ids,
                dtype=str
            )

            if X.ndim != 2 or X.shape[1] != len(BAND_NAMES):

                raise ValueError(
                    f"Unexpected feature matrix shape: {X.shape}"
                )

            if len(X) != len(y) or len(y) != len(ids):

                raise ValueError(
                    "Feature, label and Polygon_ID counts differ."
                )

            return X, y, ids, skipped_ids

        (
            X_train,
            y_train,
            train_ids,
            skipped_train
        ) = prepare_group(
            year_train,
            "training"
        )

        (
            X_validation,
            y_validation,
            validation_ids,
            skipped_validation
        ) = prepare_group(
            year_validation,
            "validation"
        )

    # Confirm all five classes are represented.

    expected_classes = set(CLASS_NAMES.keys())

    if set(np.unique(y_train)) != expected_classes:

        missing = sorted(
            expected_classes - set(np.unique(y_train))
        )

        raise ValueError(
            f"{year} training data are missing classes: {missing}"
        )

    if set(np.unique(y_validation)) != expected_classes:

        missing = sorted(
            expected_classes - set(np.unique(y_validation))
        )

        raise ValueError(
            f"{year} validation data are missing classes: {missing}"
        )

    # Confirm no polygon leakage.

    if set(train_ids).intersection(set(validation_ids)):

        raise ValueError(
            f"Polygon leakage detected in {year} datasets."
        )

    # Save model-ready data in the staging directory.

    output_npz = (
        stage_dir /
        f"FCT_Model_Data_{year}.npz"
    )

    np.savez_compressed(
        output_npz,

        X_train=X_train,

        y_train=y_train,

        X_validation=X_validation,

        y_validation=y_validation,

        train_polygon_ids=train_ids,

        validation_polygon_ids=validation_ids,

        band_names=np.asarray(BAND_NAMES)
    )

    print(
        f"Training observations: {len(y_train)}"
    )

    print(
        f"Validation observations: {len(y_validation)}"
    )

    print(
        f"Training polygons skipped: {len(skipped_train)}"
    )

    print(
        f"Validation polygons skipped: {len(skipped_validation)}"
    )

    if skipped_train:

        print(
            "Skipped training Polygon_IDs:",
            ", ".join(skipped_train)
        )

    if skipped_validation:

        print(
            "Skipped validation Polygon_IDs:",
            ", ".join(skipped_validation)
        )

    print(f"Saved: {output_npz.name}")

    return {
        "training_count": len(y_train),
        "validation_count": len(y_validation),
        "skipped_training": len(skipped_train),
        "skipped_validation": len(skipped_validation)
    }


# ==========================================================
# 7. SAVE OUTPUTS SAFELY WITH BACKUPS
# ==========================================================

def commit_outputs(staged_files):

    """
    Back up existing derived outputs before replacing them.

    The original reference GeoPackage is never modified.
    """

    existing_outputs = [
        destination
        for _, destination in staged_files
        if destination.exists()
    ]

    backup_dir = None

    if existing_outputs:

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        backup_dir = (
            SAMPLE_DIR /
            ".pre_correction_backup" /
            timestamp
        )

        backup_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for destination in existing_outputs:

            shutil.copy2(
                destination,
                backup_dir / destination.name
            )

        print(
            "\nExisting derived outputs backed up to:",
            backup_dir
        )

    replaced_destinations = []

    try:

        for staged, destination in staged_files:

            os.replace(
                staged,
                destination
            )

            replaced_destinations.append(destination)

    except Exception:

        # Restore previous files if replacement fails.

        for destination in replaced_destinations:

            backup_file = (
                backup_dir / destination.name
                if backup_dir is not None
                else None
            )

            if (
                backup_file is not None
                and backup_file.exists()
            ):

                shutil.copy2(
                    backup_file,
                    destination
                )

            elif destination.exists():

                destination.unlink()

        raise


# ==========================================================
# 8. MAIN WORKFLOW
# ==========================================================

def main():

    print(
        "\nFCT LAND USE/LAND COVER MODEL DATA PREPARATION"
    )

    print("=" * 60)

    raster_files = check_input_files()

    # Load and clean the reference samples.

    samples = load_and_clean_samples()

    # Verify all three composite rasters.

    check_raster_metadata(
        raster_files,
        samples.crs
    )

    # Create the training-validation split.

    training, validation = split_reference_samples(
        samples
    )

    # Create temporary staging directory.

    stage_dir = Path(
        tempfile.mkdtemp(
            prefix=".lulc_preparation_stage_",
            dir=SAMPLE_DIR
        )
    )

    try:

        # Save GeoPackages to staging first.

        staged_clean = (
            stage_dir / CLEAN_FILE.name
        )

        staged_train = (
            stage_dir / TRAIN_FILE.name
        )

        staged_validation = (
            stage_dir / VALIDATION_FILE.name
        )

        samples.to_file(
            staged_clean,
            layer="cleaned_reference_samples",
            driver="GPKG"
        )

        training.to_file(
            staged_train,
            layer="training_samples",
            driver="GPKG"
        )

        validation.to_file(
            staged_validation,
            layer="validation_samples",
            driver="GPKG"
        )

        print(
            "\nEXTRACTING LANDSAT SPECTRAL FEATURES"
        )

        print("=" * 60)

        summaries = {}

        # Prepare all three observation years.

        for year in YEARS:

            summaries[year] = prepare_year_data(
                year=year,
                training=training,
                validation=validation,
                raster_file=raster_files[year],
                stage_dir=stage_dir
            )

        # Prepare final output replacements.

        staged_files = [
            (staged_clean, CLEAN_FILE),
            (staged_train, TRAIN_FILE),
            (staged_validation, VALIDATION_FILE)
        ]

        for year in YEARS:

            staged_npz = (
                stage_dir /
                f"FCT_Model_Data_{year}.npz"
            )

            final_npz = (
                SAMPLE_DIR /
                f"FCT_Model_Data_{year}.npz"
            )

            staged_files.append(
                (staged_npz, final_npz)
            )

        # Commit only after all years succeed.

        commit_outputs(staged_files)

        print("\n" + "=" * 60)

        print(
            "RANDOM FOREST DATA PREPARATION COMPLETED"
        )

        print("=" * 60)

        print("\nLand-cover classes:")

        for class_id, class_name in CLASS_NAMES.items():

            print(
                f"{class_id}: {class_name}"
            )

        print("\nSpectral predictors:")

        for band in BAND_NAMES:

            print(band)

        print("\nPrepared datasets:")

        for year in YEARS:

            print(
                f"FCT_Model_Data_{year}.npz"
            )

        print("\nSummary by year:")

        for year, summary in summaries.items():

            print(
                f"{year}: "
                f"training={summary['training_count']}, "
                f"validation={summary['validation_count']}, "
                f"skipped training={summary['skipped_training']}, "
                f"skipped validation={summary['skipped_validation']}"
            )

        print(
            "\nOriginal reference samples remain unchanged."
        )

        print(
            "All preparation outputs are in Data/Training Samples."
        )

    finally:

        # Remove temporary files after execution.

        if stage_dir.exists():

            shutil.rmtree(
                stage_dir,
                ignore_errors=True
            )


if __name__ == "__main__":

    main()