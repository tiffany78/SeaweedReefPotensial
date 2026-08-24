// PARAMETER UMUM
var aoi = ee.FeatureCollection
("projects/ee-tiffanytasyaagatha/assets/Buffer24Mil_Laut_Final");
// Map.addLayer(aoi, {color:'red'}, 'AOI');
Map.centerObject(aoi, 9);

var csPlus = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED");
var QA_BAND = "cs_cdf";
var CLEAR_THRESHOLD = 0.55;
print(CLEAR_THRESHOLD);

var s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED");
var batnas = ee.Image("projects/ee-tiffanytasyaagatha/assets/Batnas");

var numScale = 20; 
var bandPredict = ['B1','B2', 'B3', 'B4', 'B8'];
var bandString = bandPredict.join(',');

var rfParams = {
  numberOfTrees: 80,
  variablesPerSplit: null,
  minLeafPopulation: 2,
  bagFraction: 0.6,
  seed: 42
};
// Mask area laut dangkal: 0-35 m
var shallowMask = batnas.lt(0).and(batnas.gte(-35));

// FUNGSI DASAR
function buildComposite(startDate, endDate) {
  return s2
    .filterDate(startDate, endDate)
    .filterBounds(aoi)
    .linkCollection(csPlus, [QA_BAND])
    .map(function(img) {
      return img.updateMask(img.select(QA_BAND).gte(CLEAR_THRESHOLD));
    })
    .median()
    .clip(aoi);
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
  print("predictors");

  return {
    predictors: predictors,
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

// Bin 0-35 m menjadi 7 kelas: 0-5, 5-10, interval 5 m
function buildDepthBin(depth) {
  var depthBin = depth.expression(
    "(d > 0 && d <= 5)  ? 1" +
    ": (d <= 10) ? 2" +
    ": (d <= 15) ? 3" +
    ": (d <= 20) ? 4" +
    ": (d <= 25) ? 5" +
    ": (d <= 30) ? 6" +
    ": (d <= 35) ? 7" +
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
    classValues: [1, 2, 3, 4, 5, 6, 7],
    classPoints: [ptsPerBin, ptsPerBin, ptsPerBin, ptsPerBin, ptsPerBin, ptsPerBin, ptsPerBin],
    region: aoi,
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
var startDate = '2025-01-01'; 
var endDate = '2026-01-01'; 
var label = '2025'; 
var numPoints = 400; 
print(label);

// RUN TRAINING
var allSamples = ee.FeatureCollection([]); 
var fc = collectTrainingSample(startDate, endDate, label, numPoints); 
// Num per bin x 7 bin 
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
    viewWindow: {min: 0, max: 35}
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
var classIds = ee.List([1, 2, 3, 4, 5, 6, 7]);
// Label kelas kedalaman
var classLabels = ee.Dictionary({
  1: '0-5 m',
  2: '5-10 m',
  3: '10-15 m',
  4: '15-20 m',
  5: '20-25 m',
  6: '25-30 m',
  7: '30-35 m'
});

// Hitung RMSE untuk setiap kelas depth_bin
var rmsePerClass = ee.FeatureCollection(
  classIds.map(function(classId) {
    classId = ee.Number(classId);
    // Ambil data testing berdasarkan kelas kedalaman aktual
    var classData = testMetricsR2.filter(
      ee.Filter.eq('depth_bin', classId)
    );
    // Jumlah data testing pada kelas tersebut
    var n = classData.size();
    // RMSE = sqrt(mean squared error)
    var rmseClass = ee.Number(
      classData.aggregate_mean('sqError')
    ).sqrt();

    return ee.Feature(null, {
      class_id: classId,
      depth_class: classLabels.get(classId),
      rmse: rmseClass,
      rmse_label: rmseClass.format('%.2f'),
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
  title: 'RMSE per Kelas Kedalaman-RF ' + label + " " + label2,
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
  },
  annotations: {
    alwaysOutside: true,
    textStyle: {
      fontSize: 11,
      bold: true,
      color: 'black'
    }
  }
});
print(rmseClassChart);