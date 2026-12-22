

from pathlib import Path

import tempfile

import os



import joblib

import numpy as np

import rasterio



from rasterio.windows import Window

from sklearn.ensemble import RandomForestClassifier





# ==========================================================

# 1. PROJECT PATHS AND SETTINGS

# ==========================================================



PROJECT_DIR = Path(r"C:\Users\Hi\OneDrive\Desktop\Abuja LULC")



DATA_DIR = PROJECT_DIR / "Data"

COMPOSITE_DIR = DATA_DIR / "Composites"

TRAINING_DIR = DATA_DIR / "Training Samples"

OUTPUT_DIR = PROJECT_DIR / "Classified Maps"



YEARS = [2015, 2020, 2025]



CLASS_NAMES = {

    0: "Built-up",

    1: "Vegetation",

    2: "Water bodies",

    3: "Bare land",

    4: "Wetlands"

}

# Class colours (RGBA) written to the accompanying QGIS style file.
CLASS_COLORS = {
    0: (220, 50, 47, 255),    # Built-up: red
    1: (46, 139, 87, 255),    # Vegetation: green
    2: (30, 144, 255, 255),   # Water bodies: blue
    3: (238, 190, 55, 255),   # Bare land: golden yellow
    4: (148, 103, 189, 255),  # Wetlands: purple
    255: (0, 0, 0, 0),        # NoData: transparent
}



BAND_NAMES = [

    "Blue",

    "Green",

    "Red",

    "NIR",

    "SWIR1",

    "SWIR2"

]



RANDOM_SEED = 42



# Process the raster in manageable row blocks.

CHUNK_ROWS = 256



# Random Forest settings.

RF_PARAMETERS = {

    "n_estimators": 500,

    "max_features": "sqrt",

    "class_weight": "balanced_subsample",

    "min_samples_split": 2,

    "min_samples_leaf": 1,

    "bootstrap": True,

    "random_state": RANDOM_SEED,

    "n_jobs": -1

}



# Output nodata value.

NODATA_VALUE = 255





# ==========================================================

# 2. CHECK INPUT FILES

# ==========================================================



def check_input_files():



    print("\nCHECKING PROJECT INPUTS")

    print("=" * 60)



    if not PROJECT_DIR.exists():

        raise FileNotFoundError(

            f"Project folder not found: {PROJECT_DIR}"

        )



    if not TRAINING_DIR.exists():

        raise FileNotFoundError(

            f"Training data folder not found: {TRAINING_DIR}"

        )



    if not COMPOSITE_DIR.exists():

        raise FileNotFoundError(

            f"Composite folder not found: {COMPOSITE_DIR}"

        )



    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )



    input_files = {}



    for year in YEARS:



        npz_file = (

            TRAINING_DIR /

            f"FCT_Model_Data_{year}.npz"

        )



        raster_file = (

            COMPOSITE_DIR /

            f"FCT_Landsat_Composite_{year}.tif"

        )



        if not npz_file.exists():

            raise FileNotFoundError(

                f"Prepared model data not found: {npz_file}"

            )



        if not raster_file.exists():

            raise FileNotFoundError(

                f"Landsat composite not found: {raster_file}"

            )



        output_map = (

            OUTPUT_DIR /

            f"FCT_LULC_Classification_{year}.tif"

        )



        output_model = (

            OUTPUT_DIR /

            f"FCT_Random_Forest_Model_{year}.joblib"

        )



        
        output_style = (
            OUTPUT_DIR /
            f"FCT_LULC_Classification_{year}.qml"
        )

        if output_map.exists() or output_model.exists() or output_style.exists():

            raise FileExistsError(

                f"Classification output already exists for {year}.\n"

                f"Map: {output_map}\n"

                f"Model: {output_model}\n"

                f"QGIS style: {output_style}\n"

                "Move or rename existing outputs before running "

                "to avoid overwriting them."

            )



        input_files[year] = {

            "npz": npz_file,

            "raster": raster_file,

            "map": output_map,

            "model": output_model,
            "style": output_style
        }



        print(f"{year}: input files found.")



    return input_files





# ==========================================================

# 3. LOAD AND VALIDATE MODEL DATA

# ==========================================================



def load_model_data(npz_file, year):



    print(f"\nLoading prepared data for {year}...")



    required_keys = [

        "X_train",

        "y_train",

        "X_validation",

        "y_validation",

        "train_polygon_ids",

        "validation_polygon_ids",

        "band_names"

    ]



    with np.load(npz_file, allow_pickle=False) as data:



        missing_keys = [

            key for key in required_keys

            if key not in data.files

        ]



        if missing_keys:

            raise ValueError(

                f"{year} NPZ is missing keys: {missing_keys}"

            )



        X_train = np.asarray(

            data["X_train"],

            dtype=np.float32

        )



        y_train = np.asarray(

            data["y_train"],

            dtype=np.int32

        )



        X_validation = np.asarray(

            data["X_validation"],

            dtype=np.float32

        )



        y_validation = np.asarray(

            data["y_validation"],

            dtype=np.int32

        )



        saved_bands = np.asarray(

            data["band_names"]

        ).tolist()



    saved_bands = [

        band.decode("utf-8") if isinstance(band, bytes)

        else str(band)

        for band in saved_bands

    ]



    if saved_bands != BAND_NAMES:

        raise ValueError(

            f"Unexpected band names or order for {year}.\n"

            f"Expected: {BAND_NAMES}\n"

            f"Found: {saved_bands}"

        )



    if X_train.ndim != 2 or X_train.shape[1] != 6:

        raise ValueError(

            f"Invalid training feature shape for {year}: "

            f"{X_train.shape}"

        )



    if X_validation.ndim != 2 or X_validation.shape[1] != 6:

        raise ValueError(

            f"Invalid validation feature shape for {year}: "

            f"{X_validation.shape}"

        )



    if len(X_train) != len(y_train):

        raise ValueError(

            f"Training feature and label counts differ for {year}."

        )



    if len(X_validation) != len(y_validation):

        raise ValueError(

            f"Validation feature and label counts differ for {year}."

        )



    if len(X_train) == 0:

        raise ValueError(

            f"No training observations available for {year}."

        )



    if not np.all(np.isfinite(X_train)):

        raise ValueError(

            f"Non-finite training values detected for {year}."

        )



    if not np.all(np.isfinite(X_validation)):

        raise ValueError(

            f"Non-finite validation values detected for {year}."

        )



    expected_classes = set(CLASS_NAMES.keys())



    training_classes = set(

        np.unique(y_train).tolist()

    )



    if training_classes != expected_classes:

        raise ValueError(

            f"Unexpected training classes for {year}.\n"

            f"Expected: {expected_classes}\n"

            f"Found: {training_classes}"

        )



    validation_classes = set(

        np.unique(y_validation).tolist()

    )



    if validation_classes != expected_classes:

        raise ValueError(

            f"Unexpected validation classes for {year}.\n"

            f"Expected: {expected_classes}\n"

            f"Found: {validation_classes}"

        )



    print(f"Training observations: {len(X_train)}")

    print(f"Validation observations reserved: {len(X_validation)}")

    print(f"Spectral predictors: {len(saved_bands)}")



    return X_train, y_train





# ==========================================================

# 4. TRAIN RANDOM FOREST MODEL

# ==========================================================



def train_random_forest(X_train, y_train, year):



    print(f"\nTRAINING RANDOM FOREST FOR {year}")

    print("=" * 60)



    model = RandomForestClassifier(

        **RF_PARAMETERS

    )



    model.fit(

        X_train,

        y_train

    )



    print("Random Forest training completed.")



    print("\nTraining class distribution:")



    for class_id, class_name in CLASS_NAMES.items():



        count = int(

            np.sum(y_train == class_id)

        )



        print(

            f"{class_id} {class_name}: {count}"

        )



    return model





# ==========================================================

# 5. CLASSIFY LANDSAT COMPOSITE IN ROW BLOCKS

# ==========================================================



def classify_raster(

    model,

    raster_file,

    output_file,

    year

):



    print(f"\nCLASSIFYING LANDSAT COMPOSITE: {year}")

    print("=" * 60)



    with rasterio.open(raster_file) as source:



        if source.count != 6:

            raise ValueError(

                f"{year} composite must contain six bands. "

                f"Found: {source.count}"

            )



        if source.crs != rasterio.crs.CRS.from_epsg(32632):

            raise ValueError(

                f"{year} composite does not use EPSG:32632."

            )



        if source.width != 3505 or source.height != 3579:

            raise ValueError(

                f"Unexpected raster dimensions for {year}: "

                f"{source.width} x {source.height}"

            )



        profile = source.profile.copy()



        profile.update(

            driver="GTiff",

            count=1,

            dtype="uint8",

            nodata=NODATA_VALUE,

            compress="deflate",

            predictor=2,

            tiled=True,

            blockxsize=256,

            blockysize=256,

            BIGTIFF="IF_SAFER"

        )



        total_valid_pixels = 0



        with rasterio.open(

            output_file,

            "w",

            **profile

        ) as destination:



            for row_start in range(

                0,

                source.height,

                CHUNK_ROWS

            ):



                row_count = min(

                    CHUNK_ROWS,

                    source.height - row_start

                )



                window = Window(

                    0,

                    row_start,

                    source.width,

                    row_count

                )



                # Read all six spectral bands.

                block = source.read(

                    window=window

                )



                # Identify pixels valid in all six bands.

                band_masks = source.read_masks(

                    window=window

                )



                valid_pixels = (

                    np.all(band_masks > 0, axis=0)

                    & np.all(np.isfinite(block), axis=0)

                )



                # Also exclude the declared nodata value.

                if source.nodata is not None:



                    if np.isnan(source.nodata):

                        valid_pixels &= np.all(

                            ~np.isnan(block),

                            axis=0

                        )



                    else:

                        valid_pixels &= np.all(

                            block != source.nodata,

                            axis=0

                        )



                # Initialise this block as nodata.

                classified_block = np.full(

                    (row_count, source.width),

                    NODATA_VALUE,

                    dtype=np.uint8

                )



                if np.any(valid_pixels):



                    # Arrange pixels as observations x bands.

                    pixel_features = np.moveaxis(

                        block[:, valid_pixels],

                        0,

                        1

                    )



                    # Predict land-cover classes.

                    predictions = model.predict(

                        pixel_features

                    )




                    unexpected_predictions = (
                        set(np.unique(predictions).tolist())
                        - set(CLASS_NAMES.keys())
                    )
                    if unexpected_predictions:
                        raise ValueError(
                            f"Unexpected class values predicted for {year}: "
                            f"{sorted(unexpected_predictions)}"
                        )

                    classified_block[

                        valid_pixels

                    ] = predictions.astype(

                        np.uint8

                    )



                    total_valid_pixels += len(predictions)



                destination.write(

                    classified_block,

                    1,

                    window=window

                )



                print(

                    f"Processed rows "

                    f"{row_start + 1} to "

                    f"{row_start + row_count} "

                    f"of {source.height}"

                )
            # Store class names as metadata; QGIS styling is supplied by a .qml sidecar.
            destination.update_tags(
                1,
                CLASS_0="Built-up",
                CLASS_1="Vegetation",
                CLASS_2="Water bodies",
                CLASS_3="Bare land",
                CLASS_4="Wetlands",
                CLASS_0_COLOR="#DC322F",
                CLASS_1_COLOR="#2E8B57",
                CLASS_2_COLOR="#1E90FF",
                CLASS_3_COLOR="#EEBE37",
                CLASS_4_COLOR="#9467BD",
                NODATA_CLASS="255"
            )


    if total_valid_pixels == 0:

        raise RuntimeError(

            f"No valid pixels were classified for {year}."

        )



    print(

        f"\nValid classified pixels: "

        f"{total_valid_pixels:,}"

    )



    print(f"Saved classified map: {output_file}")





# ==========================================================

# 6. CREATE A QGIS STYLE WITH EXACTLY FIVE LULC CLASSES

# ==========================================================


def write_qgis_style(raster_file):

    """Create a QGIS .qml sidecar containing only the five LULC classes."""

    qml_file = Path(raster_file).with_suffix(".qml")
    palette_entries = []

    for class_id, class_name in CLASS_NAMES.items():

        red, green, blue, alpha = CLASS_COLORS[class_id]
        palette_entries.append(
            f'      <paletteEntry value="{class_id}" '
            f'color="#{red:02X}{green:02X}{blue:02X}" '
            f'alpha="{alpha}" label="{class_name}"/>'
        )

    qml_content = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.40.0" styleCategories="Symbology">
  <pipe>
    <rasterrenderer type="paletted" band="1" opacity="1" alphaBand="-1" nodataColor="">
      <rasterTransparency/>
      <colorPalette>
""" + "\n".join(palette_entries) + """
      </colorPalette>
    </rasterrenderer>
    <brightnesscontrast brightness="0" contrast="0"/>
    <huesaturation colorizeOn="0" colorizeRed="255" colorizeGreen="0" colorizeBlue="0" colorizeStrength="100" grayscaleMode="0" saturation="0"/>
    <rasterresampler maxOversampling="2"/>
  </pipe>
  <blendMode>0</blendMode>
</qgis>
"""

    qml_file.write_text(qml_content, encoding="utf-8")
    print(f"Saved QGIS five-class style: {qml_file}")


# ==========================================================

# 7. SAVE RANDOM FOREST MODEL

# ==========================================================


def save_model(model, output_file):



    joblib.dump(

        model,

        output_file,

        compress=3

    )



    print(f"Saved Random Forest model: {output_file}")





# ==========================================================

# 8. MAIN WORKFLOW

# ==========================================================



def main():



    print("\nFCT LAND USE / LAND COVER RANDOM FOREST CLASSIFICATION")

    print("=" * 60)



    print("\nLand-cover classes:")



    for class_id, class_name in CLASS_NAMES.items():

        rgb = CLASS_COLORS[class_id][:3]
        hex_colour = "#{:02X}{:02X}{:02X}".format(*rgb)
        print(f"{class_id}: {class_name} | {hex_colour} | RGB {rgb}")



    print("\nSpectral predictors:")



    for band in BAND_NAMES:

        print(band)



    print("\nRandom Forest settings:")



    for parameter, value in RF_PARAMETERS.items():

        print(f"{parameter}: {value}")



    input_files = check_input_files()



    # Check that all three composites have identical grids.

    reference_metadata = None



    for year in YEARS:



        with rasterio.open(

            input_files[year]["raster"]

        ) as source:



            metadata = (

                source.crs,

                source.transform,

                source.width,

                source.height,

                source.bounds

            )



            if reference_metadata is None:

                reference_metadata = metadata



            elif metadata != reference_metadata:

                raise ValueError(

                    f"Raster grid mismatch detected for {year}."

                )



    print("\nAll three composite grids match.")



    # Stage outputs before placing them in the final folder.

    with tempfile.TemporaryDirectory(

        prefix=".rf_staging_",

        dir=OUTPUT_DIR

    ) as temporary_directory:



        staging_dir = Path(temporary_directory)



        staged_outputs = {}



        for year in YEARS:



            print("\n" + "=" * 60)

            print(f"PROCESSING YEAR: {year}")

            print("=" * 60)



            # Load prepared training data.

            X_train, y_train = load_model_data(

                input_files[year]["npz"],

                year

            )



            # Train the model.

            model = train_random_forest(

                X_train,

                y_train,

                year

            )



            # Temporary output locations.

            staged_map = (

                staging_dir /

                f"FCT_LULC_Classification_{year}.tif"

            )



            staged_model = (

                staging_dir /

                f"FCT_Random_Forest_Model_{year}.joblib"

            )




            staged_style = (
                staging_dir /
                f"FCT_LULC_Classification_{year}.qml"
            )

            # Classify the full raster.

            classify_raster(

                model,

                input_files[year]["raster"],

                staged_map,

                year

            )



            # Save the trained model.

            save_model(

                model,

                staged_model

            )



            

            # Create a QGIS style containing exactly five LULC classes.
            write_qgis_style(staged_map)

            staged_outputs[year] = {
                "map": staged_map,
                "model": staged_model,
                "style": staged_style
            }



        # Move completed outputs into the final folder.

        for year in YEARS:



            os.replace(

                staged_outputs[year]["map"],

                input_files[year]["map"]

            )



            os.replace(

                staged_outputs[year]["model"],

                input_files[year]["model"]

            )



    

            os.replace(
                staged_outputs[year]["style"],
                input_files[year]["style"]
            )

    print("\n" + "=" * 60)

    print("RANDOM FOREST CLASSIFICATION COMPLETED")

    print("=" * 60)



    print("\nGenerated classified maps:")



    for year in YEARS:

        print(

            f"{year}: "

            f"FCT_LULC_Classification_{year}.tif"

        )



    print("\nSaved Random Forest models:")



    for year in YEARS:

        print(

            f"{year}: "

            f"FCT_Random_Forest_Model_{year}.joblib"

        )



    print(f"\nOutput folder: {OUTPUT_DIR}")



    print("\nThe validation observations were not used")

    print("to train the Random Forest models.")



    print("\nClassification stage finished successfully.")





# ==========================================================

# 9. RUN SCRIPT

# ==========================================================



if __name__ == "__main__":

    main()
