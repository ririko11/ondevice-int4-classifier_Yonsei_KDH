@echo off
rem PC: double-click. Opens the webcam classifier. Without a webcam it shows real test photos instead.
chcp 65001 >nul
setlocal
set PYTHONUTF8=1
set TF_CPP_MIN_LOG_LEVEL=2
pushd "%~dp0"

set "PY=.venv311\Scripts\python.exe"
if not exist "%PY%" set "PY=C:\ondevice-object-cam\ondevice-object-cam\.venv311\Scripts\python.exe"
if exist "%PY%" goto ready
echo First run: creating .venv311. This takes a few minutes.
set "PY=.venv311\Scripts\python.exe"
py -3.11 -m venv .venv311
if errorlevel 1 goto nopython
"%PY%" -m pip install -r requirements-pc.txt
if errorlevel 1 goto fail

:ready
"%PY%" object_cam.py
if errorlevel 3 goto fail
if errorlevel 2 goto demo
if errorlevel 1 goto fail
goto end

:demo
echo No webcam: showing real test photos instead. Click the picture to change the model, QUIT to finish.
"%PY%" prepare_data.py --demo
if errorlevel 1 goto fail
"%PY%" object_cam.py --demo
if errorlevel 1 goto fail
goto end

:nopython
echo Python 3.11 is required:  winget install -e --id Python.Python.3.11
:fail
echo.
echo FAILED - see the message above
pause
:end
popd
