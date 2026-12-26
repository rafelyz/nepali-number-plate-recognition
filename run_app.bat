@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo First run: creating a private environment in .venv and installing packages - this takes a few minutes ...
  python -m venv .venv || (echo Could not create the environment. Is Python 3 installed? & pause & exit /b 1)
  .venv\Scripts\python -m pip install --upgrade pip >nul
  .venv\Scripts\python -m pip install -r requirements.txt || (echo Package install failed. & pause & exit /b 1)
)
start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8000"
.venv\Scripts\python app.py
pause
