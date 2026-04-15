@echo off
cd /d "%~dp0.."
call .venv/Scripts/activate
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0
pause
