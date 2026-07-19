@echo off
set PYTHONPATH=src
echo ==========================================
echo   GeoPhD AI Lab v1.1 - Production MVP
echo ==========================================
echo.
echo [1/2] Проверка окружения...
uv run python -m geophd_lab.core.doctor
if %errorlevel% neq 0 (
    pause
    exit /b 1
)
echo.
echo [2/2] Запуск сервера FastAPI...
echo Откройте: http://localhost:8000/docs
echo.
uv run uvicorn geophd_lab.main:app --reload --port 8000
pause
