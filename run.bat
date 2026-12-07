@echo off
rem Starts the app. The first run creates a Python environment and installs everything (about 5 to 10 minutes).
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto run

set PY=
for %%v in (3.12 3.13 3.14 3.11 3.10) do (
  if not defined PY ( py -%%v -c "import sys" >nul 2>nul && set PY=py -%%v )
)
if not defined PY ( python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,14)" >nul 2>nul && set PY=python )
if not defined PY (
  echo.
  echo Python 3.10 to 3.14 was not found on this computer.
  echo Install Python 3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH"
  echo on the first screen of the installer. Then double-click run.bat again.
  echo.
  pause
  exit /b 1
)
echo Creating the Python environment with %PY% ...
%PY% -m venv .venv || goto failed
.venv\Scripts\python -m pip install --upgrade pip || goto failed
echo Installing TensorFlow, OpenCV and Streamlit. This takes a few minutes...
.venv\Scripts\python -m pip install -r requirements.txt || goto failed

:run
echo Starting the app. It opens in your browser at http://localhost:8501 . Close this window to stop it.
.venv\Scripts\python -m streamlit run app.py
pause
exit /b 0

:failed
echo.
echo Setting up failed. Send a photo of this window to get help.
rmdir /s /q .venv 2>nul
pause
exit /b 1
