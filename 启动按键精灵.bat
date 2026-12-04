@echo off
cd /d "%~dp0"

rem Find a Python interpreter that has the required packages installed.
set "PY="
for /d %%D in ("%USERPROFILE%\.workbuddy\binaries\python\versions\*") do call :probe "%%D\python.exe"
call :probe "%USERPROFILE%\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
for /f "delims=" %%i in ('where python 2^>nul') do call :probe "%%i"
for /f "delims=" %%i in ('where py 2^>nul') do call :probe "%%i"

if not defined PY goto notfound
"%PY%" "%~dp0key_wizard.py"
exit /b %ERRORLEVEL%

:probe
if defined PY exit /b
if not exist %1 exit /b
%1 -c "import wx,pynput" >nul 2>&1 || exit /b
set "PY=%~1"
exit /b

:notfound
echo Python with wxPython and pynput not found.
echo Install Python 3 then run: python -m pip install -r requirements.txt
pause
exit /b 1
