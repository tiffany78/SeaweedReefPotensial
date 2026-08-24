@echo off
cd /d "%~dp0"

echo ==========================================
echo Menjalankan Aplikasi Pemetaan
echo ==========================================

if not exist ".venv\Scripts\activate.bat" (
    echo Environment belum ditemukan.
    echo Jalankan install_env.bat terlebih dahulu.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

echo Membuka aplikasi Streamlit...
python -m streamlit run app.py

pause