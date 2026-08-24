// ROI buffer Asmat
var asmatBuffer = ee.FeatureCollection(
  "projects/ee-tiffanytasyaagatha/assets/Buffer24Mil_Laut_Final"
);
var roi = asmatBuffer.geometry();
var THRESHOLD = 0.55;

var candidates = [
  {name: '2023_year', start: '2023-01-01', end: '2024-01-01'},
  {name: '2024_year', start: '2024-01-01', end: '2025-01-01'},
  {name: '2025_year', start: '2024-01-01', end: '2026-01-01'},

  {name: '2025_q1', start: '2025-01-01', end: '2025-04-01'},
  {name: '2025_q2', start: '2025-04-01', end: '2025-07-01'},
  {name: '2025_q3', start: '2025-07-01', end: '2025-10-01'},
  {name: '2025_q4', start: '2025-10-01', end: '2026-01-01'}
];

// DATASET
var s2Sr = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED');
var csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');

var visRgb = {
  bands: ['B4', 'B3', 'B2'],
  min: 0,
  max: 0.3
};

// FUNGSI UNTUK 1 QUARTER
function buildQuarterComparison(candidate, roi, threshold) {
  var s2 = s2Sr
    .filterBounds(roi)
    .filterDate(candidate.start, candidate.end);

  // Tambahkan band cs_cdf ke setiap image Sentinel-2
  var linked = s2.linkCollection(csPlus, ['cs_cdf']);

  // Mask berdasarkan threshold cs_cdf
  var masked = linked.map(function(img) {
    var clearMask = img.select('cs_cdf').gte(threshold);
    return img.updateMask(clearMask);
  });

  // Median composite
  var medianComp = masked.median().clip(roi).multiply(0.0001);

  return {
    name: candidate.name,
    median: medianComp,
  };
}

// LOOP SEMUA RENTANG WAKTU
Map.centerObject(roi, 8.5);
Map.addLayer(roi, {color: 'red'}, 'ROI', false);

candidates.forEach(function(candidate, idx) {
  var result = buildQuarterComparison(candidate, roi, THRESHOLD);

  Map.addLayer(
    result.median,
    visRgb,
    candidate.name + ' - Median',
    true
  );

  var rgbVis = result.median.visualize({
    bands: ['B4', 'B3', 'B2'],
    min: 0,
    max: 0.3
  });

  Export.image.toDrive({
    image: result.median.visualize({
      bands: ['B4', 'B3', 'B2'],
      min: 0,
      max: 0.3
    }),
    description: candidate.name + '_RGB',
    folder: 'GEE_RGB',
    region: roi,
    crs: 'EPSG:32754',
    scale: 20,
    maxPixels: 1e13
  });
});