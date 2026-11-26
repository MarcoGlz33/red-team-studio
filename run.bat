@echo off
setlocal
cd /d "%~dp0"

rem Prefer a project virtualenv when present.
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

"%PY%" --version >nul 2>&1
if errorlevel 1 (
    echo Python was not found. Install Python 3.12+ or create .venv first.
    exit /b 1
)

"%PY%" -c "import fastapi, uvicorn, httpx, pydantic_settings, anyio" >nul 2>&1
if errorlevel 1 (
    echo Missing dependencies. Run:  "%PY%" -m pip install -r requirements.txt
    exit /b 1
)

if not exist ".env" echo Note: no .env found; using defaults. Copy .env.example to .env to configure.

rem Loopback only: the app has no authentication.
"%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8377
