@echo off
cd /d "%~dp0"
echo =========================================================
echo O1-Pro-DEV: CSV Dataset Training Test
echo =========================================================
echo Activating UV Environment...
call .venv\Scripts\activate.bat

echo Running training script in REAL-TIME mode...
python -u train_csv.py

echo.
echo =========================================================
echo Test Completed! Opening Test Results...
echo =========================================================
if exist "test_results\csv_training_summary.txt" start notepad "test_results\csv_training_summary.txt"
if exist "test_results\csv_training_loss.png" start "" "test_results\csv_training_loss.png"
echo =========================================================
