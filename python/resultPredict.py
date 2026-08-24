from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

# KONFIGURASI
ROOT = ""
BASE_DIR = Path(__file__).resolve().parent.parent
MODE = "reef" # "seaweed" or "reef"

if MODE == "seaweed":
    print("\n============== ANALISIS RUMPUT LAUT ========================")
    ROOT = BASE_DIR / "seaweed"
elif MODE == "reef":
    print("\n============== ANALISIS TERUMBU KARANG ========================")
    ROOT = BASE_DIR / "reef"
else:
    raise SystemExit("Tipe Analisis Tidak Sesuai")
    
INPUT_FOLDER = ROOT / "input"
PNG_FOLDER = ROOT / "output"
OUTPUT_CSV = ROOT / "ringkasan_luas_kelas.csv"
OUTPUT_GRAPH = ROOT / f"grafik_perubahan_{MODE}.png"
SHOW_PLOT = False
TIF_PATTERN = "*.tif"

# Perhitungan hitung luas
def calculate_class_areas(tif_path):
    with rasterio.open(tif_path) as src:
        arr = src.read(1)

        if src.crs is None or not src.crs.is_projected:
            raise ValueError(
                f"{tif_path.name}: CRS tidak projected. "
                "Kode ini mengasumsikan raster projected (mis. EPSG:32754) agar luas bisa dihitung langsung."
            )

        pixel_width = abs(src.transform.a)
        pixel_height = abs(src.transform.e)
        pixel_area_m2 = pixel_width * pixel_height

        count_0 = int(np.count_nonzero(arr == 0))
        count_1 = int(np.count_nonzero(arr == 1))

        area_0_m2 = count_0 * pixel_area_m2
        area_1_m2 = count_1 * pixel_area_m2
        total_area_m2 = area_0_m2 + area_1_m2
        percentage_seaweed = round((area_1_m2 / total_area_m2) * 100, 2)

        return {
            "file_name": "_".join(tif_path.stem.split("_")[:2]),
            "pixel_size_x": pixel_width,
            "pixel_size_y": pixel_height,
            "pixel_area_m2": pixel_area_m2,
            "total_area_ha": total_area_m2 / 10000.0,
            "area_class_0_ha": area_0_m2 / 10000.0,
            "area_class_1_ha": area_1_m2 / 10000.0,
            "percentage_seaweed": percentage_seaweed,
        }

# Pembuatan visualisasi PNG
def save_png_from_geotiff(tif_path, output_folder, show_plot=SHOW_PLOT):
    tif_path = Path(tif_path)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    with rasterio.open(tif_path) as src:
        arr = src.read(1)

    # Default hitam untuk semua nilai selain 0 dan 1
    rgb = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    # 0 = putih
    rgb[arr == 0] = [255, 255, 255]
    # 1 = merah
    rgb[arr == 1] = [255, 0, 0]

    out_png = output_folder / f"{tif_path.stem}.png"
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title("Hasil Prediksi Asmat " + tif_path.stem)
    ax.axis("off")

    plt.savefig(out_png, dpi=300, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    print(f"PNG tersimpan: {out_png}")

# Proses seluruh file 
PNG_FOLDER.mkdir(parents=True, exist_ok=True) # membuat folder
tif_files = sorted(INPUT_FOLDER.glob(TIF_PATTERN)) # mengurutkan file

if len(tif_files) == 0:
    raise FileNotFoundError(f"Tidak ada file .tif di folder: {INPUT_FOLDER}")
results = []

for tif in tif_files:
    print(f"\nMemproses: {tif.name}")

    # PNG
    save_png_from_geotiff(tif, PNG_FOLDER, show_plot=SHOW_PLOT)

    # Hitung luas
    info = calculate_class_areas(tif)
    results.append(info)

# Simpan CSV
df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print(f"\nCSV ringkasan tersimpan: {OUTPUT_CSV}")
print(df[[
    "file_name",
    "area_class_1_ha", "percentage_seaweed"
]])