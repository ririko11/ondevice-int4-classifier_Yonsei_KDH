@echo off
rem PC: double-click. Copies the needed files to the Raspberry Pi, measures speed there,
rem brings the numbers back to results\ (and into the slides), then starts the classifier on the Pi screen.
rem The Pi password is asked for 3 times and is not saved.
setlocal
set PYTHONUTF8=1
pushd "%~dp0"
set "PIUSER="
set "PIIP="
set /p PIUSER=Raspberry Pi account:
set /p PIIP=Raspberry Pi IP address:
if "%PIUSER%"=="" goto fail
if "%PIIP%"=="" goto fail

echo [1/3] copy files and measure speed on the Pi
tar -cf - object_cam.py classifier.py requirements-pi.txt run_pi.sh README.md models assets | ssh %PIUSER%@%PIIP% "mkdir -p ~/lab-classifier && cd ~/lab-classifier && tar -xf - && sed -i 's/\r$//' run_pi.sh && bash run_pi.sh icon && bash run_pi.sh bench"
if errorlevel 1 goto fail

echo [2/3] bring the speed results back
if not exist results mkdir results
scp %PIUSER%@%PIIP%:lab-classifier/results/speed_Linux_aarch64.csv results/
if errorlevel 1 echo Could not bring the results back. Continuing.
set "PY=.venv311\Scripts\python.exe"
if not exist "%PY%" set "PY=C:\ondevice-object-cam\ondevice-object-cam\.venv311\Scripts\python.exe"
if exist "%PY%" "%PY%" update_slides.py

echo [3/3] start on the Pi touchscreen
ssh -t %PIUSER%@%PIIP% "cd ~/lab-classifier && bash run_pi.sh"
if errorlevel 1 goto fail
goto end

:fail
echo.
echo FAILED - read the message above. If it could not connect, check the account, IP address and Wi-Fi.
:end
popd
pause
