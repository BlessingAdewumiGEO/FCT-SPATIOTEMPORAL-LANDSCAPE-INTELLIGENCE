
/********************************************************
 PROJECT: FCT ABUJA LULC CHANGE ANALYSIS
 STAGE 2: FCT BOUNDARY AND SIX AREA COUNCILS
 DATA SOURCE: FAO GAUL 2025
********************************************************/

// 1. Load Nigeria's first-level administrative boundaries
var admin1 = ee.FeatureCollection(
  'FAO/GAUL/2025/level1'
);

// 2. Extract the Federal Capital Territory
var fct = admin1.filter(
  ee.Filter.eq('GAUL1_NAME', 'Federal Capital Territory')
);

// 3. Load second-level administrative boundaries
var admin2 = ee.FeatureCollection(
  'FAO/GAUL/2025/level2'
);

// 4. Extract the six Area Councils within FCT
var areaCouncils = admin2.filter(
  ee.Filter.eq('GAUL1_NAME', 'Federal Capital Territory')
);

// 5. Print Area Council names
print('FCT Area Councils:',
      areaCouncils.aggregate_array('GAUL2_NAME').sort());

print('Number of Area Councils:', areaCouncils.size());

// 6. Calculate individual Area Council areas
var areaStatistics = areaCouncils.map(function(feature) {
  var area = feature.geometry().area(1).divide(1000000);

  return feature.set('Area_km2', area);
});

print('Area Council area statistics:', areaStatistics);

// 7. Clear and centre the map
Map.clear();
Map.centerObject(fct, 9);

// 8. Display FCT outer boundary
Map.addLayer(
  fct.style({
    color: 'FF0000',
    fillColor: '00000000',
    width: 3
  }),
  {},
  'FCT Boundary'
);

// 9. Display individual Area Council boundaries
Map.addLayer(
  areaCouncils.style({
    color: '0000FF',
    fillColor: '00000000',
    width: 2
  }),
  {},
  'Six FCT Area Councils'
);

/***************************************************************
 PROJECT: FCT ABUJA LAND USE/LAND COVER CHANGE ANALYSIS
 STAGE 3: LANDSAT IMAGE ACQUISITION AND PREPROCESSING

 Study years: 2015, 2020, 2025
 Season: November - February
 Data: Landsat Collection 2, Tier 1, Level 2
 Resolution: 30 metres
***************************************************************/

// =============================================================
// 1. STUDY AREA: FEDERAL CAPITAL TERRITORY
// =============================================================

var admin1 = ee.FeatureCollection(
  'FAO/GAUL/2025/level1'
);

var fct = admin1.filter(
  ee.Filter.eq('GAUL1_NAME', 'Federal Capital Territory')
);

print('FCT boundary:', fct);
print('FCT feature count:', fct.size());

Map.clear();
Map.centerObject(fct, 9);

Map.addLayer(
  fct.style({
    color: 'FF0000',
    fillColor: '00000000',
    width: 2
  }),
  {},
  'FCT Boundary'
);

// =============================================================
// 2. CLOUD MASKING AND SURFACE REFLECTANCE PREPROCESSING
// =============================================================

function prepareLandsat(image) {

  // Identify clouds, cloud shadows, cirrus, snow and fill pixels
  var qa = image.select('QA_PIXEL');

  var cloudMask = qa.bitwiseAnd(63).eq(0);

  // Remove radiometrically saturated pixels
  var saturationMask = image.select('QA_RADSAT').eq(0);

  // Select optical surface reflectance bands and apply scaling
  var opticalBands = image.select([
    'SR_B2',
    'SR_B3',
    'SR_B4',
    'SR_B5',
    'SR_B6',
    'SR_B7'
  ])
  .multiply(0.0000275)
  .add(-0.2)
  .rename([
    'Blue',
    'Green',
    'Red',
    'NIR',
    'SWIR1',
    'SWIR2'
  ]);

  // Apply quality masks
  return opticalBands
    .updateMask(cloudMask)
    .updateMask(saturationMask)
    .copyProperties(image, ['system:time_start']);
}

// =============================================================
// 3. LANDSAT 8 COLLECTION
// =============================================================

var landsat8 = ee.ImageCollection(
  'LANDSAT/LC08/C02/T1_L2'
);

// =============================================================
// 4. LANDSAT 9 COLLECTION
// =============================================================

var landsat9 = ee.ImageCollection(
  'LANDSAT/LC09/C02/T1_L2'
);

// =============================================================
// 5. DEFINE DRY-SEASON PERIODS
// =============================================================

// 2015: November 2014 - February 2015
var collection2015 = landsat8
  .filterBounds(fct.geometry())
  .filterDate('2014-11-01', '2015-03-01')
  .map(prepareLandsat);

// 2020: November 2019 - February 2020
var collection2020 = landsat8
  .filterBounds(fct.geometry())
  .filterDate('2019-11-01', '2020-03-01')
  .map(prepareLandsat);

// 2025: November 2024 - February 2025
var collection2025 = landsat8
  .merge(landsat9)
  .filterBounds(fct.geometry())
  .filterDate('2024-11-01', '2025-03-01')
  .map(prepareLandsat);

// =============================================================
// 6. CHECK IMAGE AVAILABILITY
// =============================================================

print('2015 Landsat image count:', collection2015.size());
print('2020 Landsat image count:', collection2020.size());
print('2025 Landsat image count:', collection2025.size());

// =============================================================
// 7. GENERATE MEDIAN SEASONAL COMPOSITES
// =============================================================

var composite2015 = collection2015
  .median()
  .clip(fct);

var composite2020 = collection2020
  .median()
  .clip(fct);

var composite2025 = collection2025
  .median()
  .clip(fct);

// =============================================================
// 8. DISPLAY TRUE COLOUR COMPOSITES
// =============================================================

var trueColour = {
  bands: ['Red', 'Green', 'Blue'],
  min: 0.0,
  max: 0.3,
  gamma: 1.3
};

Map.addLayer(
  composite2015,
  trueColour,
  'Landsat Composite 2015',
  false
);

Map.addLayer(
  composite2020,
  trueColour,
  'Landsat Composite 2020',
  false
);

Map.addLayer(
  composite2025,
  trueColour,
  'Landsat Composite 2025',
  true
);

// =============================================================
// 9. DISPLAY FALSE COLOUR COMPOSITES
// =============================================================

var falseColour = {
  bands: ['NIR', 'Red', 'Green'],
  min: 0.0,
  max: 0.4,
  gamma: 1.3
};

Map.addLayer(
  composite2015,
  falseColour,
  'False Colour 2015',
  false
);

Map.addLayer(
  composite2020,
  falseColour,
  'False Colour 2020',
  false
);

Map.addLayer(
  composite2025,
  falseColour,
  'False Colour 2025',
  false
);

// =============================================================
// 10. DISPLAY PROJECT SUMMARY
// =============================================================

print('====================================');
print('FCT ABUJA LULC PROJECT');
print('Season: November - February');
print('Resolution: 30 metres');
print('Composite method: Median');
print('Years: 2015, 2020 and 2025');
print('====================================');

print('2015 Composite:', composite2015);
print('2020 Composite:', composite2020);
print('2025 Composite:', composite2025);
// STEP 1: Check the spectral bands

print('2015 Composite Bands:', composite2015.bandNames());

print('2020 Composite Bands:', composite2020.bandNames());

print('2025 Composite Bands:', composite2025.bandNames());
// STEP 2: Check valid pixel coverage

function checkCoverage(image, year) {
  var validPixels = image.select('Blue')
    .mask()
    .unmask(0)
    .rename('valid');

  var coverage = validPixels.reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: fct.geometry(),
    scale: 30,
    crs: 'EPSG:32632',
    maxPixels: 1e13,
    tileScale: 4
  });

  var percentage = ee.Number(coverage.get('valid'))
    .multiply(100);

  print(year + ' valid coverage (%):', percentage);
}

checkCoverage(composite2015, '2015');
checkCoverage(composite2020, '2020');
checkCoverage(composite2025, '2025');
// STEP 3: Check image projections

print('2015 Projection:',
  composite2015.select('Blue').projection());

print('2020 Projection:',
  composite2020.select('Blue').projection());

print('2025 Projection:',
  composite2025.select('Blue').projection());

// Inspect the native projection of the original Landsat scenes

print('2015 Projection:',
  collection2015.first().select('Blue').projection());

print('2020 Projection:',
  collection2020.first().select('Blue').projection());

print('2025 Projection:',
  collection2025.first().select('Blue').projection());
  // COMMON EXPORT GRID
var commonCRS = 'EPSG:32632';

var commonTransform = [
  30, 0, 314085,
  0, -30, 1075215
];

// BANDS TO EXPORT
var exportBands = [
  'Blue',
  'Green',
  'Red',
  'NIR',
  'SWIR1',
  'SWIR2'
];

// EXPORT 2015 COMPOSITE
Export.image.toDrive({
  image: composite2015.select(exportBands),
  description: 'FCT_Landsat_Composite_2015',
  folder: 'Abuja_LULC',
  fileNamePrefix: 'FCT_Landsat_Composite_2015',
  region: fct.geometry(),
  crs: commonCRS,
  crsTransform: commonTransform,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF'
});

// EXPORT 2020 COMPOSITE
Export.image.toDrive({
  image: composite2020.select(exportBands),
  description: 'FCT_Landsat_Composite_2020',
  folder: 'Abuja_LULC',
  fileNamePrefix: 'FCT_Landsat_Composite_2020',
  region: fct.geometry(),
  crs: commonCRS,
  crsTransform: commonTransform,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF'
});

// EXPORT 2025 COMPOSITE
Export.image.toDrive({
  image: composite2025.select(exportBands),
  description: 'FCT_Landsat_Composite_2025',
  folder: 'Abuja_LULC',
  fileNamePrefix: 'FCT_Landsat_Composite_2025',
  region: fct.geometry(),
  crs: commonCRS,
  crsTransform: commonTransform,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF'
});
// EXPORT FCT STUDY AREA BOUNDARY

Export.table.toDrive({
  collection: fct,
  description: 'FCT_Study_Area_Boundary',
  folder: 'Abuja_LULC',
  fileNamePrefix: 'FCT_Study_Area_Boundary',
  fileFormat: 'SHP'
});