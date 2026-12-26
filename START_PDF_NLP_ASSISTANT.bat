@echo off
setlocal EnableExtensions

cd /d "%~dp0"
set "PROJECT_ROOT=%CD%"
set "VENV_PYTHON=%PROJECT_ROOT%\.venv\Scripts\python.exe"
set "APP_FILE=src\pdf_nlp_assistant\ui\streamlit_app.py"
set "PORT=8501"
set "APP_URL=http://localhost:%PORT%"

echo ============================================================
echo   PDF NLP Assistant (Streamlit-Only Mode)
echo ============================================================
echo Project root : %PROJECT_ROOT%
echo Python       : %VENV_PYTHON%
echo Entrypoint   : %APP_FILE%
echo URL          : %APP_URL%
echo.

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment Python not found:
    echo         %VENV_PYTHON%
    echo Please create or restore .venv before launching.
    pause
    exit /b 1
)

if not exist "%APP_FILE%" (
    echo [ERROR] Streamlit entrypoint not found:
    echo         %PROJECT_ROOT%\%APP_FILE%
    pause
    exit /b 1
)

echo Checking port %PORT%...
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }"
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Port %PORT% is already in use.
    echo Please stop the existing process on port %PORT% before starting.
    echo (Do NOT stop unrelated system processes.)
    pause
    exit /b 1
)

echo Opening browser at %APP_URL% ...
start "" "%APP_URL%"

echo Starting Streamlit (no FastAPI / Uvicorn required)...
echo Press Ctrl+C to stop the server.
echo.

"%VENV_PYTHON%" -m streamlit run "%APP_FILE%" --server.port %PORT% --server.headless true
set "EXIT_CODE=%ERRORLEVEL%"

if %EXIT_CODE% NEQ 0 (
    echo.
    echo [ERROR] Streamlit exited with error code %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)

endlocal
