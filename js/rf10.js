// PARAMETER UMUM
var bufferFc = ee.FeatureCollection
("projects/ee-tiffanytasyaagatha/assets/Buffer24Mil_Laut_Final");
var buffer = bufferFc.geometry();
// Map.centerObject(buffer, 8);

var csPlus = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED");
var QA_BAND = "cs_cdf";
var CLEAR_THRESHOLD = 0.55;
print(CLEAR_THRESHOLD);

var s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED");
var batnas = ee.Image("projects/ee-tiffanytasyaagatha/assets/Batnas");

var numScale = 20;  
var bandPredict = ['B1', 'B2', 'B3', 'B4', 'B8'];
var bandString = bandPredict.join(',');

var rfParams = {
  numberOfTrees: 80,
  variablesPerSplit: null,
  minLeafPopulation: 2,
  bagFraction: 0.6,
  seed: 42
};
// Mask area laut dangkal: 0-10 m
var shallowMask = batnas.lt(0).and(batnas.gte(-10));

// FUNGSI DASAR
function buildComposite(startDate, endDate) {
  return s2
    .filterDate(startDate, endDate)
    .filterBounds(buffer)
    .linkCollection(csPlus, [QA_BAND])
    .map(function(img) {
      return img.updateMask(img.select(QA_BAND).gte(CLEAR_THRESHOLD));
    })
    .median()
    .clip(buffer);
}

function buildPredictors(startDate, endDate) {
  var composite = buildComposite(startDate, endDate);

  var ndwi = composite.normalizedDifference(['B3', 'B8']).rename('NDWI');
  var waterMask = ndwi.gt(0);
  
  var predictors = composite.select(bandPredict)
  .multiply(0.0001)
  .updateMask(waterMask)
  .updateMask(shallowMask)
  .toFloat();
  
  // Implementasi Focal Mean
  var predictorsSmooth = predictors.focalMean({
    radius: 20,
    units: 'meters'
  });
  print("predictorsSmooth");
  
  return {
    predictors: predictorsSmooth,
    waterMask: waterMask,
    composite: composite
  };
}

function buildDepthLabel(waterMask) {
  return batnas
    .multiply(-1)
    .rename('depth')
    .toFloat()
    .updateMask(shallowMask)
    .updateMask(waterMask);
}

// Bin 0-10 m menjadi 5 kelas: 0-2, 2-4, interval 2 m
function buildDepthBin(depth) {
  var depthBin = depth.expression(
    "(d > 0 && d <= 2)  ? 1" +
    ": (d <= 4) ? 2" +
    ": (d <= 6) ? 3" +
    ": (d <= 8) ? 4" +
    ": (d <= 10) ? 5" +
    ": 0", {
      d: depth
    }
  ).rename('depth_bin').toInt();
  return depthBin.updateMask(depth.mask());
}

// TRAINING SAMPLE
function collectTrainingSample(startDate, endDate, label, ptsPerBin) {
  var prep = buildPredictors(startDate, endDate);
  var predictors = prep.predictors;
  var waterMask = prep.waterMask;
  var depth = buildDepthLabel(waterMask);
  var depthBin = buildDepthBin(depth);

  var stack = predictors.addBands(depth).addBands(depthBin);

  var sample = stack.stratifiedSample({
    numPoints: 0,
    classBand: 'depth_bin',
    classValues: [1, 2, 3, 4, 5],
    classPoints: [ptsPerBin, ptsPerBin, ptsPerBin, ptsPerBin, ptsPerBin],
    region: buffer,
    scale: numScale,
    seed: 42,
    geometries: false,
    dropNulls: true,
    tileScale: 4
  }).map(function(f) {
    return f.set('period', label);
  });
  return sample;
}

// SPESIFIKASI TRAINING
var startDate = '2024-01-01'; 
var endDate = '2025-01-01'; 
var label = '2024'; 
print(label);
var numPoints = 400; 

// RUN TRAINING
var allSamples = ee.FeatureCollection([]); 
var fc = collectTrainingSample(startDate, endDate, label, numPoints); 
// Num per bin x 5 bin 
allSamples = allSamples.merge(fc); 

// TRAIN / TEST SPLIT 
var split = 0.7; 
var sampleRand = allSamples.randomColumn('rand', 42); 
var trainSet = sampleRand.filter(ee.Filter.lt('rand', split)); 
var testSet = sampleRand.filter(ee.Filter.gte('rand', split)); 

// TRAIN MODEL
var rf = ee.Classifier.smileRandomForest(rfParams).setOutputMode('REGRESSION');
var trainedRF = rf.train({
  features: trainSet,
  classProperty: 'depth',
  inputProperties: bandPredict
});

// EVALUASI 
// Prediksi data uji
var testPred = testSet.classify(trainedRF);
// rata-rata actual depth
var meanActual = ee.Number(testPred.aggregate_mean('depth'));
// hitung error hanya sekali
var evalFC = testPred.map(function(f) {
  var a = ee.Number(f.get('depth'));
  var p = ee.Number(f.get('classification'));
  var err = a.subtract(p);
  return f.set({
    absErr: err.abs(),
    sqErr: err.pow(2),
    totSq: a.subtract(meanActual).pow(2)
  });
});

// EVALUASI MODEL
var sse = ee.Number(evalFC.aggregate_sum('sqErr'));
var sst = ee.Number(evalFC.aggregate_sum('totSq'));
var r2  = ee.Number(1).subtract(sse.divide(sst));
var rmse = ee.Number(evalFC.aggregate_mean('sqErr')).sqrt();
print('TEST R2:', r2);
print('TEST RMSE:', rmse);

// ACTUAL VS PREDICTED PLOT
var chart = ui.Chart.feature.byFeature(
  testPred,
  'depth',
  ['classification']
)
.setChartType('ScatterChart')
.setOptions({
  title: 'Actual vs Predicted Depth (RF)',
  hAxis: {title: 'Actual Depthpr Batnas'},
  vAxis: {title: 'Predicted Depth (RF)'},
  pointSize: 3,
  trendlines: {0: {showR2: false, visibleInLegend: false}}
});
print(chart);

// RESIDUAL PLOT
var residuals = testPred.map(function(f){
  var actual = ee.Number(f.get('depth'));
  var pred = ee.Number(f.get('classification'));
  
  return f.set('residual', actual.subtract(pred));
});
var residualChart = ui.Chart.feature.byFeature(
  residuals,
  'depth',
  ['residual']
)
.setChartType('ScatterChart')
.setOptions({
  title: 'Residual Plot - RF',
  hAxis: {
    title: 'Predicted Depth (m)',
    viewWindow: {min: 0, max: 10}
  },
  vAxis: {
    title: 'Residual = Actual - Predicted (m)',
    baseline: 0,
    baselineColor: 'red'
  },
  pointSize: 3,
  trendlines: {
    0: {
      showR2: false,
      visibleInLegend: false
    }
  }
});
print(residualChart);

// RMSE PER KELAS KEDALAMAN
var classIds = ee.List([1, 2, 3, 4, 5]);
// Label kelas untuk ditampilkan pada chart
var classLabels = ee.Dictionary({
  1: '0-2 m',
  2: '2-4 m',
  3: '4-6 m',
  4: '6-8 m',
  5: '8-10 m'
});

// Hitung RMSE untuk setiap kelas depth_bin
var rmsePerClass = ee.FeatureCollection(
  classIds.map(function(classId) {
    classId = ee.Number(classId);
    // Ambil data testing sesuai kelas kedalaman
    var classData = evalFC.filter(ee.Filter.eq('depth_bin', classId));
    // Jumlah data pada kelas tersebut
    var n = classData.size();
    // RMSE = sqrt(mean squared error)
    var rmseClass = ee.Number(classData.aggregate_mean('sqErr')).sqrt();

    return ee.Feature(null, {
      class_id: classId,
      depth_class: classLabels.get(classId),
      rmse: rmseClass,
      n_test: n
    });
  })
);

// BAR CHART RMSE PER KELAS
var rmseClassChart = ui.Chart.feature.byFeature(
  rmsePerClass,
  'depth_class',
  ['rmse']
)
.setChartType('ColumnChart')
.setOptions({
  title: 'RMSE per Kelas Kedalaman-RF ' + label + ' ' + label2,
  hAxis: {
    title: 'Kelas Kedalaman Aktual'
  },
  vAxis: {
    title: 'RMSE (m)',
    minValue: 0
  },
  legend: {
    position: 'none'
  },
  bar: {
    groupWidth: '70%'
  }
});
print(rmseClassChart);