@echo off
cd /d "%~dp0"
echo Creating Python virtual environment...
py -3.11 -m venv .venv
if errorlevel 1 (
  echo Could not find Python 3.11. Install Python 3.11 and enable Add Python to PATH.
  pause
  exit /b 1
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo Installation failed. Check your internet connection and Python installation.
  pause
  exit /b 1
)
echo Setup complete. Double-click run_windows.bat to start the dashboard.
pause
