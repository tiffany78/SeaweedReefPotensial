# Aplikasi Pemetaan Potensi Wilayah Pesisir Kabupaten Asmat

Aplikasi ini merupakan perangkat lunak hasil tugas akhir berbasis web lokal yang dibangun menggunakan Streamlit. Aplikasi digunakan untuk menampilkan hasil pemetaan kedalaman air, area potensial budidaya rumput laut, dan area potensial habitat terumbu karang.

## Kebutuhan Sistem

Sebelum menjalankan aplikasi, pengguna perlu memastikan bahwa perangkat telah memiliki:

1. Sistem operasi Windows.
2. Python versi 3.10 atau versi yang kompatibel.
3. Koneksi internet pada saat instalasi library pertama kali.
4. Browser web, seperti Google Chrome, Microsoft Edge, atau Mozilla Firefox.

## Struktur Folder

Struktur folder aplikasi adalah sebagai berikut:

```text
Code/
│
├── app.py
├── requirements.txt
├── install_env.bat
├── run_app.bat
│
├── data/
├── geojsonReef/
├── geojsonSeaweed/
├── js/
├── python/
├── reef/
├── rgb_layer/
└── seaweed/
```

File `app.py` merupakan file utama aplikasi Streamlit. File `requirements.txt` berisi daftar library yang dibutuhkan. File `install_env.bat` digunakan untuk membuat environment dan menginstal library, sedangkan file `run_app.bat` digunakan untuk menjalankan aplikasi.

## Cara Instalasi Program

Langkah instalasi program adalah sebagai berikut:

1. Pastikan Python 3.10 telah terinstal pada perangkat.
2. Ekstrak atau salin folder aplikasi ke path yang diinginkan.
3. Buka folder aplikasi.
4. Jalankan file `install_env.bat` dengan cara klik dua kali.
5. Tunggu hingga proses pembuatan environment dan instalasi library selesai.
6. Setelah instalasi selesai, aplikasi siap dijalankan.

File `install_env.bat` akan membuat environment Python lokal bernama `.venv` di dalam folder aplikasi. Environment ini digunakan agar library aplikasi tidak bercampur dengan instalasi Python utama pada perangkat pengguna.

## Cara Menggunakan Executable Program Setelah Diinstal

Setelah proses instalasi selesai, aplikasi dapat dijalankan dengan langkah berikut:

1. Buka folder aplikasi.
2. Jalankan file `run_app.bat` dengan cara klik dua kali.
3. Program akan mengaktifkan environment `.venv` secara otomatis.
4. Aplikasi Streamlit akan dijalankan melalui file `app.py`.
5. Browser akan terbuka dan menampilkan aplikasi.
6. Jika browser tidak terbuka otomatis, pengguna dapat membuka alamat berikut secara manual:

```text
http://localhost:8501
```

Pada aplikasi, pengguna dapat memilih menu yang tersedia untuk menampilkan hasil pemetaan kedalaman air, area potensial rumput laut, dan area potensial terumbu karang. Pengguna juga dapat memilih parameter tertentu, seperti tahun, jenis kedalaman maksimum, atau jenis layer yang ingin ditampilkan.