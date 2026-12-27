@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERREUR] Environnement Python absent. Suivez la section Installation du README.
    pause
    exit /b 1
)
where npm >nul 2>nul
if errorlevel 1 (
    echo [ERREUR] Node.js absent. Installez-le depuis https://nodejs.org
    pause
    exit /b 1
)
if not exist "web\node_modules" (
    echo Installation des dependances du site...
    call npm --prefix web ci
    if errorlevel 1 ( pause & exit /b 1 )
)
if not exist "web\.next\BUILD_ID" (
    echo Construction du site...
    call npm --prefix web run build
    if errorlevel 1 ( pause & exit /b 1 )
)

start "Atelier TLN - API" .venv\Scripts\python.exe run_api.py
start "" http://localhost:3100
echo Site : http://localhost:3100   (Ctrl+C pour arreter, puis fermez la fenetre de l'API)
call npm --prefix web start
endlocal
