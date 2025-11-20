@echo off
echo ============================================================
echo            EdgeSegFormer Full Setup Script
echo ============================================================
echo.

REM --- Variables ---
set ZIP_FILE=EdgeSegFormer_Project_updated.zip
set OUT_DIR=EdgeSegFormer_Project
set VENV_DIR=%OUT_DIR%\venv

echo Checking for %ZIP_FILE% ...
if not exist "%ZIP_FILE%" (
    echo ERROR: %ZIP_FILE% not found in this folder!
    echo Make sure this .bat file is placed with the zip file.
    pause
    exit /b
)

echo.
echo ------------------------------------------------------------
echo Extracting project...
echo ------------------------------------------------------------
powershell -command "Expand-Archive -Path '%ZIP_FILE%' -DestinationPath '%OUT_DIR%' -Force"
echo Extraction completed!
echo.

echo ------------------------------------------------------------
echo Creating Python virtual environment...
echo ------------------------------------------------------------
py -m venv "%VENV_DIR%"
if %errorlevel% neq 0 (
    echo ERROR: Failed to create virtual environment.
    pause
    exit /b
)
echo Virtual environment created!

echo ------------------------------------------------------------
echo Activating virtual environment...
echo ------------------------------------------------------------
call "%VENV_DIR%\Scripts\activate.bat"
if %errorlevel% neq 0 (
    echo ERROR: Failed to activate venv.
    pause
    exit /b
)
echo Venv activated!

echo ------------------------------------------------------------
echo Installing requirements...
echo ------------------------------------------------------------
pip install --upgrade pip
pip install -r "%OUT_DIR%\requirements.txt"
if %errorlevel% neq 0 (
    echo ERROR: Requirements installation failed.
    pause
    exit /b
)
echo Requirements installed successfully!

echo ------------------------------------------------------------
echo Running test training (1 epoch on sample data)...
echo ------------------------------------------------------------
cd "%OUT_DIR%"
python -m src.train --data_root data/sample_images --batch 2 --epochs 1
echo.
echo Test training completed!
echo.

echo ------------------------------------------------------------
echo Opening project folder...
echo ------------------------------------------------------------
explorer "%cd%"

echo.
echo ============================================================
echo Setup Finished Successfully!
echo You can now start working on your EdgeSegFormer project.
echo ============================================================
pause
