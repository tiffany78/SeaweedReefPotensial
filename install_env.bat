@echo off
cd /d "%~dp0"

echo ==========================================
echo Membuat virtual environment untuk aplikasi
echo ==========================================

where python >nul 2>nul
if errorlevel 1 (
    echo Python tidak ditemukan.
    echo Pastikan Python 3.10 sudah terinstal dan sudah ditambahkan ke PATH.
    pause
    exit /b 1
)

echo Membuat environment .venv...
python -m venv .venv

echo Mengaktifkan environment...
call .venv\Scripts\activate.bat

echo Memperbarui pip...
python -m pip install --upgrade pip

echo Menginstal library dari requirements.txt...
python -m pip install -r requirements.txt

echo.
echo Instalasi selesai.
echo Jalankan aplikasi menggunakan run_app.bat
pause