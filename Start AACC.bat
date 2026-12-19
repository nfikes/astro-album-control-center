@echo off
rem Starts the app with the Python on PATH (install requirements.txt into it first).
where pythonw >nul 2>nul && (start "" pythonw "%~dp0launch.py" & exit /b)
where py >nul 2>nul && (start "" py -3 "%~dp0launch.py" & exit /b)
echo Python 3 was not found on PATH. See README.md, Run from source.
pause
