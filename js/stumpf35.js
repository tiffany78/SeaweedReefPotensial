// PARAMETER UMUM
var buffer = ee.FeatureCollection("projects/ee-tiffanytasyaagatha/assets/Buffer24Mil_Laut_Final");
Map.centerObject(buffer, 8.5);

var csPlus = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED");
var QA_BAND = "cs_cdf";
var CLEAR_THRESHOLD = 0.55;
var s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED");
var batnas = ee.Image("projects/ee-tiffanytasyaagatha/assets/Batnas");
var numScale = 20;
var shallowMask = batnas.lt(0).and(batnas.gte(-35));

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

// Reflectance 0-1 + water mask
function buildWaterReflectance(startDate, endDate) {
  var composite = buildComposite(startDate, endDate);
  var scaled = composite.select(['B2', 'B3', 'B4', 'B8']).multiply(0.0001);

  var ndwi = scaled.normalizedDifference(['B3', 'B8']).rename('NDWI');
  var waterMask = ndwi.gt(0);

  var img = scaled.updateMask(waterMask).updateMask(shallowMask).toFloat();

  return {
    composite: composite,
    scaled: scaled,
    img: img,
    waterMask: waterMask
  };
}

function buildDepthLabel(waterMask) {
  return batnas
    .multiply(-1)
    .rename('depth')
    .toFloat()
    .updateMask(waterMask)
    .updateMask(shallowMask);
}

// Bin 0-35 m menjadi 7 kelas: 0-5, 5-10, ..., 30-35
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

// EVALUASI REGRESI + PLOT
function evaluateRegression(testPred, actualProp, predProp, label) {
  // Perhitungan Residual + Error
  var evalData = testPred.map(function(f) {
    var actual = ee.Number(f.get(actualProp));
    var pred = ee.Number(f.get(predProp));

    // residual = actual - predicted
    var residual = actual.subtract(pred);
    return f.set({
      residual: residual,
      absError: residual.abs(),
      sqError: residual.pow(2)
    });
  });

  // R2 BERDASARKAN SSres / SStot
  // Rata-rata nilai aktual
  var meanActual = ee.Number(evalData.aggregate_mean(actualProp));
  // Tambahkan SSres dan SStot ke setiap titik uji
  var evalDataR2 = evalData.map(function(f) {
    var actual = ee.Number(f.get(actualProp));
    var pred = ee.Number(f.get(predProp));

    // SSres = (actual - predicted)^2
    var ssRes = actual.subtract(pred).pow(2);
    // SStot = (actual - mean actual)^2
    var ssTot = actual.subtract(meanActual).pow(2);

    return f.set({
      ssRes: ssRes,
      ssTot: ssTot
    });
  });

  // Jumlah SSres dan SStot
  var totalSSres = ee.Number(evalDataR2.aggregate_sum('ssRes'));
  var totalSStot = ee.Number(evalDataR2.aggregate_sum('ssTot'));
  // R2 = 1 - SSres/SStot
  var r2 = ee.Number(1).subtract(totalSSres.divide(totalSStot));

  // HITUNG RMSE
  var rmse = ee.Number(evalDataR2.aggregate_mean('sqError')).sqrt();

  // Hasil Evaluasi
  print('======================');
  print(label);
  print('R2  :', r2);
  print('RMSE:', rmse);

  // ACTUAL VS PREDICTED PLOT
  var actualPredChart = ui.Chart.feature.byFeature(
    evalDataR2,
    actualProp,
    [predProp]
  )
  .setChartType('ScatterChart')
  .setOptions({
    title: 'Actual vs Predicted - ' + label,
    hAxis: {
      title: 'Actual Depth (m)',
      viewWindow: {min: 0, max: 35}
    },
    vAxis: {
      title: 'Predicted Depth (m)',
      viewWindow: {min: 0, max: 35}
    },
    pointSize: 3,
    trendlines: {
      0: {
        visibleInLegend: false,
        showR2: false
      }
    }
  });

  print(actualPredChart);

  // RESIDUAL PLOT
  var residualChart = ui.Chart.feature.byFeature(
    evalDataR2,
    predProp,
    ['residual']
  )
  .setChartType('ScatterChart')
  .setOptions({
    title: 'Residual Plot - ' + label,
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
        visibleInLegend: false,
        showR2: false
      }
    }
  });

  print(residualChart);

  // RETURN HASIL
  return {
    evalData: evalDataR2,
    r2: r2,
    rmse: rmse
  };
}

// STUMPF
function runStumpf(startDate, endDate, label, ptsPerBin, showLayer) {
  var prep = buildWaterReflectance(startDate, endDate);
  var img = prep.img;
  var waterMask = prep.waterMask;

  var depth = buildDepthLabel(waterMask);
  var depthBin = buildDepthBin(depth);

  var n = 1000;
  var eps = 1e-6;
  
  print('B2 B3');
  print('35');
  var stumpfX = img.expression(
    'log(n * b1) / log(n * b2)', {
      n: n,
      b1: img.select('B2').add(eps), // band 1
      b2: img.select('B3').add(eps) // band 2
    }
  ).rename('X');

  var stack = ee.Image.constant(1).rename('constant')
    .addBands(stumpfX)
    .addBands(depth)
    .addBands(depthBin);

  var sample = stack.stratifiedSample({
    numPoints: 0,
    classBand: 'depth_bin',
    classValues: [1,2,3,4,5,6,7],
    classPoints: [ptsPerBin,ptsPerBin,ptsPerBin,ptsPerBin,ptsPerBin,ptsPerBin,ptsPerBin],
    region: buffer,
    scale: numScale,
    seed: 42,
    geometries: false,
    dropNulls: true,
    tileScale: 4
  });

  var split = 0.7;
  var rand = sample.randomColumn('rand', 42);
  var trainSet = rand.filter(ee.Filter.lt('rand', split));
  var testSet  = rand.filter(ee.Filter.gte('rand', split));

  // linear regression: depth = a + b*X
  var lr = trainSet.reduceColumns({
    reducer: ee.Reducer.linearRegression({
      numX: 2, // constant + X
      numY: 1
    }),
    selectors: ['constant', 'X', 'depth']
  });

  var coeff = ee.Array(lr.get('coefficients'));
  var a = ee.Number(coeff.get([0, 0]));
  var b = ee.Number(coeff.get([1, 0]));

  print('Stumpf coefficients - ' + label, {
    intercept: a,
    slope: b
  });

  var testPred = testSet.map(function(f) {
    var x = ee.Number(f.get('X'));
    var pred = a.add(b.multiply(x));
    return f.set('pred_stumpf', pred);
  });

  evaluateRegression(testPred, 'depth', 'pred_stumpf', 'Stumpf - ' + label);

  var depthStumpf = ee.Image.constant(a)
    .add(stumpfX.multiply(b))
    .rename('Depth_Stumpf')
    .max(0).min(35);

  Map.addLayer(
    depthStumpf,
    {min: 0, max: 35,   
    palette: [
    '#f7fbff', // 0-1
    '#deebf7', // 1-2
    '#c6dbef', // 2-3
    '#9ecae1', // 3-4
    '#6baed6', // 4-5
    '#4292c6', // 5-6
    '#2171b5']}, 'Stumpf ' + label, showLayer
  );
  
  return {
    prediction: depthStumpf,
    testPred: testPred,
    intercept: a,
    slope: b
  };
}

var resultStumpf = runStumpf(
  '2025-01-01', '2026-01-01',
  'Median',
  400,
  false
);