@echo off
setlocal
set "ISAAC62=C:\Users\andre\Desktop\IsaacSim\IsaacSim"
set "SCRIPT_DIR=C:\Users\andre\Desktop\IsaacSim\IsaacSim_scripts"

if not exist "%ISAAC62%\python.bat" (
  echo ERROR: No se encuentra Isaac Sim 6.2 en "%ISAAC62%".
  exit /b 1
)
if not exist "%SCRIPT_DIR%\harvest_env.py" (
  echo ERROR: No se encuentra harvest_env.py en "%SCRIPT_DIR%".
  exit /b 1
)

call "%ISAAC62%\python.bat" "%SCRIPT_DIR%\harvest_env.py" %*
exit /b %errorlevel%
