@echo off
setlocal
if not defined ISAAC_SIM_ROOT (
  echo Set ISAAC_SIM_ROOT to the Isaac Sim installation directory.
  exit /b 1
)
set "SCRIPT_DIR=%~dp0..\simulation"
if not exist "%ISAAC_SIM_ROOT%\python.bat" (
  echo ERROR: Isaac Sim python.bat not found at "%ISAAC_SIM_ROOT%\python.bat".
  exit /b 1
)
call "%ISAAC_SIM_ROOT%\python.bat" "%SCRIPT_DIR%\harvest_env.py" %*
exit /b %errorlevel%
