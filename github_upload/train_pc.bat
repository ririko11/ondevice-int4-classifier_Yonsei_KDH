@echo off
rem PC: double-click after putting your own photos (JPG) into photos\(name)\ . Retrains and converts the models.
chcp 65001 >nul
setlocal
set PYTHONUTF8=1
set TF_CPP_MIN_LOG_LEVEL=2
pushd "%~dp0"
set "PY=.venv311\Scripts\python.exe"
if not exist "%PY%" set "PY=C:\ondevice-object-cam\ondevice-object-cam\.venv311\Scripts\python.exe"
if not exist "%PY%" goto nopython
if not exist data\features.npz "%PY%" prepare_data.py
if errorlevel 1 goto fail
"%PY%" train.py
if errorlevel 1 goto fail
"%PY%" evaluate.py --fast
if errorlevel 1 goto fail
echo.
echo DONE - now run send_to_pi.bat to copy the new models to the Raspberry Pi.
goto end
:nopython
echo Run run_pc.bat once first.
:fail
echo.
echo FAILED - see the message above
:end
popd
pause
