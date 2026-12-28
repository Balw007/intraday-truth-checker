@echo off
title Intraday Truth Checker
setlocal
cd /d "%~dp0"
call "%~dp0setup_env.cmd"
if errorlevel 1 goto :end
"%TC_PYTHON%" -m truthchecker practice
:end
pause
