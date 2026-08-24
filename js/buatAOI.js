// PARAMETER
var jarak = 24 * 1852; // 24 mil laut ke meter

// LOAD DATA
// Batas administrasi
var batas = ee.FeatureCollection("projects/ee-tiffanytasyaagatha/assets/gadm41_IDN_2");
print(batas.limit(5));
var asmat = batas.filter(ee.Filter.eq('NAME_2', 'Asmat'));

// Garis pantai RBI
var garisPantai = ee.FeatureCollection(
  "projects/ee-tiffanytasyaagatha/assets/Garis50K"
).filterBounds(asmat);
var garisPantaiRaw = ee.FeatureCollection(
  "projects/ee-tiffanytasyaagatha/assets/Garis50K"
);

// BUAT AOI
// Gabungkan semua garis pantai
var coastline = garisPantai.geometry().dissolve();
// Clip coastline ke sekitar Asmat (biar tidak ambil garis jauh)
var coastlineClipped = coastline.intersection(
  asmat.geometry().buffer(1000), // buffer kecil saja
  ee.ErrorMargin(1)
);
// Bufer 24 Mil
var buffer24 = coastlineClipped.buffer(jarak);
// Geometry daratan
var daratan = asmat.geometry();
// Ambil hanya bagian laut
var lautOnly = buffer24.difference(daratan, ee.ErrorMargin(1))
  .intersection(lautAsmat, ee.ErrorMargin(1));
// Hilangkan artefak kecil
var lautClean = lautOnly.simplify(100);

// CONVERT KE FEATURE COLLECTION
var bufferLautFC = ee.FeatureCollection([
  ee.Feature(lautClean)
]);

// VISUALISASI
Map.centerObject(asmat, 8);
Map.addLayer(asmat, {color: 'blue'}, 'Asmat');
Map.addLayer(lautClean, {color: 'cyan'}, 'Buffer Laut Final');

// EXPORT
Export.table.toAsset({
  collection: bufferLautFC,
  description: 'Buffer24Mil_Laut_FINAL',
  assetId: 'projects/ee-tiffanytasyaagatha/assets/Buffer24Mil_Laut_FINAL'
});