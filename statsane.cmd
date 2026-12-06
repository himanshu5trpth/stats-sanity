@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
python "%SCRIPT_DIR%stats-sanity\scripts\statsane.py" %*
exit /b %ERRORLEVEL%
