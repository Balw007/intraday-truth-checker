@echo off
rem Used by the other start files: finds Python and prepares the folder .venv with exactly the packages named in requirements.lock.
set PYTHONUTF8=1
set "PYTHONPATH=%~dp0src"
set "TC_PYTHON=%~dp0.venv\Scripts\python.exe"
set PY=
set CONDA_DIR=
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3" "%SystemDrive%\anaconda3") do if not defined CONDA_DIR if exist "%%~D\python.exe" set "CONDA_DIR=%%~D"
rem Python from Anaconda needs this folder for secure connections
if defined CONDA_DIR set "PATH=%PATH%;%CONDA_DIR%\Library\bin"

if not exist ".venv\requirements.lock" goto :find
fc /b requirements.lock .venv\requirements.lock >nul 2>&1
if errorlevel 1 goto :find
"%TC_PYTHON%" -c "import numpy, scipy, pyarrow, requests, sklearn, yaml, threadpoolctl" >nul 2>&1
if not errorlevel 1 exit /b 0

:find
set "NEED=import sys, ssl, venv; sys.exit(sys.version_info[:2] != (3, 13))"
py -3.13 -c "%NEED%" >nul 2>&1
if not errorlevel 1 set PY=py -3.13
if defined PY goto :install
python -c "%NEED%" >nul 2>&1
if not errorlevel 1 set PY=python
if defined PY goto :install
if not defined CONDA_DIR goto :nopython
"%CONDA_DIR%\python.exe" -c "%NEED%" >nul 2>&1
if not errorlevel 1 set PY="%CONDA_DIR%\python.exe"
if defined PY goto :install

:nopython
echo.
echo   Python 3.13 was not found. A newer one does not fit the packages this program is tested with.
echo   Open PowerShell, run this line, and then start this file again:
echo       winget install Python.Python.3.13
echo.
exit /b 1

:install
echo.
echo   Setting up. This needs the internet and takes a few minutes, only the first time.
echo   Please leave this window open.
echo.
%PY% -m venv --clear .venv > setup_log.txt 2>&1
if errorlevel 1 goto :failed
"%TC_PYTHON%" -m pip install --disable-pip-version-check --require-hashes --only-binary :all: -r requirements.lock >> setup_log.txt 2>&1
if errorlevel 1 goto :failed
copy /y requirements.lock .venv\requirements.lock >nul
exit /b 0

:failed
type setup_log.txt
echo.
echo   The setup did not finish. The reason is in the lines above and in setup_log.txt.
echo   If it is about a connection, check the internet and start this file again.
echo.
exit /b 1
