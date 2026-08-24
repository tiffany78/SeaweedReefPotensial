// ROI Bali 
var trainROI = bali2;
// ROI buffer Asmat
var asmatBuffer = ee.FeatureCollection(
  "projects/ee-tiffanytasyaagatha/assets/roi_batnas_35_2025"
);
var asmatROI = asmatBuffer.geometry();
Map.centerObject(asmatBuffer, 8.7);
// Map.centerObject(bali2, 15.5);

// PARAMETER UMUM
var csPlus = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED");
var QA_BAND = "cs_cdf";
var CLEAR_THRESHOLD = 0.55;
var s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED");
var label = 'Class';

// Band prediktor
var bands = ['B2', 'B3', 'B4', 'B8A'];
var base = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12'];

// Visualisasi klasifikasi
var classVis = {
  min: 0,
  max: 1,
  palette: ['white', 'red']
};

// TRAINING POINTS
var training = seaweed2.merge(nonseaweed2);
print('Training points:', training);

// FUNGSI CLOUD MASK
function maskCloud(img) {
  return img.updateMask(img.select(QA_BAND).gte(CLEAR_THRESHOLD));
}

// FUNGSI MEMBANGUN KOMPOSIT 0-1
function buildComposite01(startDate, endDate, roi, layerName, showLayer) {
  var collection = s2
    .filterDate(startDate, endDate)   // endDate eksklusif
    .filterBounds(roi)
    .linkCollection(csPlus, [QA_BAND])
    .map(maskCloud);

  // Median komposit
  var compositeRaw = ee.Image(collection.median()).clip(roi);

  // Scale 0-1 hanya untuk band yang dipakai model
  var scaled = compositeRaw
    .select(base)
    .multiply(0.0001);

  // NDWI dihitung dari citra yang sudah di-scale
  var ndwi = scaled.normalizedDifference(['B3', 'B8']).rename('NDWI');
  var composite = scaled.addBands(ndwi);

  Map.addLayer(
    composite,
    {bands: ['B4', 'B3', 'B2'], min: 0, max: 0.3},
    'RGB - ' + layerName,
    showLayer
  );

  return {
    image: composite
  };
}

// FUNGSI EKSPERIMEN PER QUARTER
function runExperiment(name, startDate, endDate) {
  var trainResult = buildComposite01(
    startDate, endDate, trainROI,
    'Bali ' + name,
    false
  );

  var compositeTrain = ee.Image(trainResult.image);
  var inputTrain = compositeTrain.select(bands);

  var samples = inputTrain.sampleRegions({
    collection: training,
    properties: [label],
    scale: 20,
    geometries: true,
    tileScale: 4
  }).filter(ee.Filter.notNull(bands));

  var withRandom = samples.randomColumn('random', 42);
  var trainSet = withRandom.filter(ee.Filter.lt('random', 0.7));
  var testSet  = withRandom.filter(ee.Filter.gte('random', 0.7));

  var classifier = ee.Classifier.smileRandomForest({
    numberOfTrees: 80,
    variablesPerSplit: null,
    minLeafPopulation: 2,
    bagFraction: 0.6,
    seed: 42
  }).train({
    features: trainSet,
    classProperty: label,
    inputProperties: bands
  });

  var testClassification = testSet.classify(classifier);
  var testCM = testClassification.errorMatrix(label, 'classification');
  
  // Prediksi Bali
  var pred = inputTrain
  .classify(classifier)
  .clip(trainROI)
  .rename('classification');
    
  var waterMask = compositeTrain.select('NDWI').gt(0);

  var predWithNDWI = pred
    .updateMask(waterMask)
    .rename('classification');
  Map.addLayer(predWithNDWI, classVis, 'Bali Predict - ' + name, false);

  // Asmat Quarter yang sama
  var asmatResult = buildComposite01(
    startDate, endDate, asmatROI,
    'Asmat ' + name,
    true
  );

  var compositeAsmat = ee.Image(asmatResult.image);
  var inputAsmat = compositeAsmat.select(bands);

  var predAsmat = inputAsmat
    .classify(classifier)
    .clip(asmatROI)
    .rename('classification');
  Map.addLayer(predAsmat, classVis, 'Predict Asmat - ' + name, true);
  
  var predInsideBuffer = predAsmat
    .clip(asmatROI)
    .rename('classification');

  var predExport = predInsideBuffer
    .unmask(-999, false)
    .toInt16();
  
  // Evaluasi Model
  print('=== ' + name + ' ===');
  print('Confusion Matrix:', testCM);
  print('Test OA:', testCM.accuracy());
  print('Recall / Producers Accuracy:', testCM.producersAccuracy());
  print('Precision / Users Accuracy:', testCM.consumersAccuracy());
}

// DAFTAR QUARTER
var candidates = [
  {name: '2025_q1', start: '2025-01-01', end: '2025-04-01'},
  {name: '2025_q2', start: '2025-04-01', end: '2025-07-01'},
  {name: '2025_q3', start: '2025-07-01', end: '2025-10-01'},
  {name: '2025_q4', start: '2025-10-01', end: '2026-01-01'}
];

// RUN FUNCTION
candidates.forEach(function(c) {
  runExperiment(c.name, c.start, c.end);
});