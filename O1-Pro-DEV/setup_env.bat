@echo off
setlocal EnableDelayedExpansion

echo.
echo ==============================================================
echo   O1-Pro-DEV - Windows GTX 1650 SUPER Inference Setup
echo   Python 3.12.10 ^| UV ^| PyTorch 2.10.0 ^| Triton 3.7 required
echo ==============================================================
echo.

where uv >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [1/6] Installing uv...
    powershell -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if %ERRORLEVEL% neq 0 (
        echo ERROR: uv installation failed.
        pause
        exit /b 1
    )
) else (
    echo [1/6] uv is already installed.
)

echo [2/6] Installing Python 3.12.10 through uv...
uv python install 3.12.10
if %ERRORLEVEL% neq 0 (
    echo ERROR: Python 3.12.10 install failed.
    pause
    exit /b 1
)

echo [3/6] Recreating isolated .venv...
if exist .venv (
    rmdir /s /q .venv
)
uv venv --python 3.12.10 --seed .venv
if %ERRORLEVEL% neq 0 (
    echo ERROR: virtual environment creation failed.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

set TRITON_HOME=%CD%\.triton_home
set TRITON_CACHE_DIR=%CD%\.triton_cache
set TEMP=%CD%\.tmp
set TMP=%CD%\.tmp
if not exist "%TRITON_HOME%" mkdir "%TRITON_HOME%"
if not exist "%TRITON_CACHE_DIR%" mkdir "%TRITON_CACHE_DIR%"
if not exist "%TEMP%" mkdir "%TEMP%"

echo [4/6] Installing PyTorch 2.10.0 CUDA 12.8...
uv pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
if %ERRORLEVEL% neq 0 (
    echo ERROR: PyTorch 2.10.0 CUDA 12.8 install failed.
    pause
    exit /b 1
)

echo [5/6] Installing Windows inference dependencies...
uv pip install -r requirements-windows-inference.txt
if %ERRORLEVEL% neq 0 (
    echo ERROR: Dependency install failed.
    echo Triton 3.7 is mandatory. If triton-windows==3.7.* is not available, this setup must stop.
    pause
    exit /b 1
)

echo [6/6] Running environment smoke test...
python gpu_smoke_test.py --strict-triton37
if %ERRORLEVEL% neq 0 (
    echo ERROR: GPU smoke test failed.
    pause
    exit /b 1
)

echo.
echo Setup complete.
echo Activate: .venv\Scripts\activate.bat
echo Test:     python gpu_smoke_test.py --strict-triton37
echo Inference python: python inference.py
echo.
pause
