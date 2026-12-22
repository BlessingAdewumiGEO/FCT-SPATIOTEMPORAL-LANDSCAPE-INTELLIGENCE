# FCT Spatiotemporal Landscape Intelligence

Land use/land cover (LULC) dynamics in the Federal Capital Territory (FCT), Abuja, Nigeria, for 2015, 2020 and 2025, using Landsat imagery, Random Forest classification and post-classification change detection.

![2025 LULC map](Maps%20and%20Figures/Final%20LULC%20Maps/FCT_LULC_Map_2025.png)

## Highlights

- Mapped built-up area rose from **724.6 km² (9.6%) in 2015 to 2,525.6 km² (33.3%) in 2025**.
- Mapped vegetation fell from **1,837.0 km² (24.2%) to 882.2 km² (11.6%)**.
- Polygon-level overall accuracy is **84.7% to 87.9%**. Reliability differs strongly between classes (see [Accuracy assessment](#accuracy-assessment)).

## Research aim

To analyse the composition, distribution and transformation of land cover across the FCT between 2015 and 2025, with particular attention to urban expansion.

## Objectives

1. Map LULC across the FCT for 2015, 2020 and 2025.
2. Assess the accuracy and reliability of the classifications.
3. Quantify changes in land-cover composition and identify the major transitions.
4. Examine the spatial patterns of landscape transformation, especially urban expansion.

## Study area

The FCT boundary was taken from the FAO GAUL 2025 level 1 dataset. The analysed area is **7,576.8 km²** (8,418,716 pixels of 30 m), identical in all three years. Projection: WGS 84 / UTM zone 32N (EPSG:32632).

## Data

| Dataset | Description |
|---|---|
| Landsat 8 OLI, Collection 2 Tier 1 Level 2 | 2015 and 2020 composites |
| Landsat 8 and 9, Collection 2 Tier 1 Level 2 | 2025 composite |
| Study area boundary | FAO GAUL 2025 |
| Reference polygons | Digitised from Google Earth Pro imagery (recorded reference date: 15 February of each study year) |

## Methodology

### 1. Compositing (Google Earth Engine)

| Composite | Acquisition window |
|---|---|
| 2015 | November 2014 to February 2015 |
| 2020 | November 2019 to February 2020 |
| 2025 | November 2024 to February 2025 |

- Fill, dilated cloud, cirrus, cloud, cloud shadow and snow pixels masked using `QA_PIXEL`.
- Radiometrically saturated pixels removed using `QA_RADSAT`.
- Surface reflectance scaling applied (×0.0000275, −0.2).
- Seasonal median composite of six bands: Blue, Green, Red, NIR, SWIR1, SWIR2.
- All years exported to a common 30 m grid.

### 2. Reference data

Five classes: **Built-up, Vegetation, Water bodies, Bare land, Wetlands**.

- Polygons were split 70:30 into training and validation sets, stratified by year and class (random seed 42).
- Each polygon is one observation, described by the median value of each band over the pixels it touches.

| Year | Training polygons | Validation polygons |
|---|---|---|
| 2015 | 552 | 240 |
| 2020 | 591 | 257 |
| 2025 | 359 | 157 |

### 3. Classification

A separate scikit-learn `RandomForestClassifier` was trained for each year and applied pixel by pixel.

| Parameter | Value |
|---|---|
| `n_estimators` | 500 |
| `max_features` | `sqrt` |
| `class_weight` | `balanced_subsample` |
| `min_samples_split` / `min_samples_leaf` | 2 / 1 |
| `bootstrap` | True |
| `random_state` | 42 |

The predictors are the six spectral bands. No spectral indices or ancillary variables were used.

### 4. Change detection

Post-classification comparison of the classified maps for 2015–2020, 2020–2025 and 2015–2025, producing directional transition maps, transition matrices and class area statistics.

## Accuracy assessment

Each validation polygon was assigned the most frequent mapped class within it and compared with its reference label.

| Year | Overall accuracy | Kappa | Macro F1 | Weighted F1 |
|---|---|---|---|---|
| 2015 | 86.7% | 0.814 | 0.780 | 0.859 |
| 2020 | 87.9% | 0.830 | 0.722 | 0.857 |
| 2025 | 84.7% | 0.784 | 0.758 | 0.834 |

Producer's accuracy (PA) and user's accuracy (UA), in percent:

| Class | 2015 PA / UA | 2020 PA / UA | 2025 PA / UA |
|---|---|---|---|
| Built-up | 84.5 / 93.8 | 88.5 / 94.7 | 98.4 / 89.9 |
| Vegetation | 89.6 / 84.5 | 93.4 / 83.8 | 93.5 / 80.6 |
| Water bodies | 100.0 / 82.4 | 90.5 / 90.5 | 50.0 / 100.0 |
| Bare land | 91.1 / 83.7 | 95.0 / 86.5 | 82.1 / 76.2 |
| Wetlands | 22.2 / 100.0 | 0.0 / 0.0 | 35.7 / 100.0 |

Full confusion matrices are in [`Accuracy Assessment`](Accuracy%20Assessment).

## Results

### Class area

| Class | 2015 km² (%) | 2020 km² (%) | 2025 km² (%) | Net change 2015–2025 (km²) |
|---|---|---|---|---|
| Built-up | 724.6 (9.6) | 1,093.0 (14.4) | 2,525.6 (33.3) | +1,801.0 |
| Vegetation | 1,837.0 (24.2) | 1,495.3 (19.7) | 882.2 (11.6) | −954.7 |
| Water bodies | 22.4 (0.3) | 36.5 (0.5) | 19.9 (0.3) | −2.5 |
| Bare land | 4,913.8 (64.9) | 4,811.7 (63.5) | 3,720.5 (49.1) | −1,193.4 |
| Wetlands | 79.0 (1.0) | 140.4 (1.9) | 428.7 (5.7) | +349.7 |

### Main transitions, 2015–2025

| Transition | Area (km²) |
|---|---|
| Bare land → Built-up | 1,683.9 |
| Vegetation → Bare land | 767.5 |
| Vegetation → Built-up | 229.5 |
| Bare land → Vegetation | 225.7 |

About 46% of the study area changed mapped class between 2015 and 2025. The mapped built-up expansion was much faster in 2020–2025 (+1,432.6 km²) than in 2015–2020 (+368.4 km²).

![Transitions 2015–2025](Maps%20and%20Figures/Change%20Detection/FCT_LULC_Transition_Map_2015_2025.png)

## Interpretation and limitations

- **Wetland estimates are unreliable.** Wetlands were largely missed in all years, so the mapped wetland increase should not be treated as an observed change.
- **Water change is uncertain**, particularly given the 50% producer's accuracy in 2025.
- **Built-up and bare land are confused.** Some mapped transitions, such as 121.1 km² from Built-up to Bare land (2015–2025), are likely to include classification error.
- Areas are pixel counts from the classified maps. They are not error-adjusted and have no confidence intervals.
- Accuracy is measured per polygon, not by area-weighted probability sampling.
- The train/validation split is random, not spatially blocked. A few validation polygons share pixels with training polygons (8, 7 and 9 in 2015, 2020 and 2025). Excluding them changes overall accuracy by less than one percentage point.
- Errors in individual maps carry into post-classification change estimates.

## Repository structure

```text
├── Data/                 Study boundary and training/reference samples
├── Scripts/              Earth Engine and Python scripts
├── Classified Maps/      Classified rasters, QGIS styles, trained models
├── Accuracy Assessment/  Accuracy tables and confusion matrices
├── Area Statistics/      Area, change and transition tables
└── Maps and Figures/     LULC maps, transition maps and charts
```

## Workflow

| Step | Script |
|---|---|
| 1. Build composites | `FCT_Landsat_Composite_GEE.js` |
| 2. Inspect imagery | `01_display_reference_imagery.py` |
| 3. Digitise reference polygons | `FCT_reference_digitiser.py` |
| 4. Clean, split and extract features | `prepare_random_forest_data.py` |
| 5. Train and classify | `FCT_Random_Forest_Classification.py` |
| 6. Assess accuracy | `FCT_Accuracy_Assessment.py` |
| 7. Detect change | `change_detection.py` |
| 8. Compute area statistics | `FCT_LULC_Area_Statistics.py` |
| 9. Produce maps | `FCT_LULC_Map_Production.py` |

## Software

Google Earth Engine; Python with NumPy, pandas, GeoPandas, Rasterio, Shapely, pyproj, scikit-learn, Matplotlib and joblib; QGIS style files for map symbology. The saved models were created with scikit-learn 1.9.1.

## Data availability and reproducibility

The three Landsat composites (about 420 MB each) are not stored here because of GitHub's file size limit. Regenerate them with the Earth Engine script and place them in `Data/composites/`.

Before running the Python scripts:

- Change `PROJECT_DIR`, which is set to a local Windows path.
- On case-sensitive systems, match folder names: the scripts use `Data/Composites` and `Data/Training Samples`.
- Move existing classification outputs aside. The classification script will not overwrite them.

## Research significance

The project provides a consistent, three-date picture of where the mapped FCT landscape changed, as a basis for further work on urban growth and environmental planning. Its class-level limitations should be considered before any planning use.

## Author

**Blessing Banji Adewumi**  
GitHub: [BlessingAdewumiGEO](https://github.com/BlessingAdewumiGEO)
