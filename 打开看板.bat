@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "HERE=%~dp0"
set "PORTFILE=%HERE%dashboard\port.txt"

rem 1) 服务已在跑：直接开浏览器
powershell -NoProfile -ExecutionPolicy Bypass -Command "try{(Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 'http://127.0.0.1:8765/api/ping')|Out-Null;exit 0}catch{exit 1}" >nul 2>nul
if not errorlevel 1 (
  echo 看板服务已在运行，正在打开浏览器...
  if exist "%PORTFILE%" (
    set /p P=<"%PORTFILE%"
    start "" "http://127.0.0.1:!P!/index.html"
  ) else (
    start "" "http://127.0.0.1:8765/index.html"
  )
  exit /b 0
)

rem 2) 找 Python
set "PY="
where python >nul 2>nul && set "PY=python"
if not defined PY where py >nul 2>nul && set "PY=py -3"
if not defined PY (
  for %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if exist "%%~fD\python.exe" set "PY=%%~fD\python.exe"
  )
)
if not defined PY goto nopython

rem 3) 后台起服务
echo 正在启动看板服务（首次约 2-3 秒）...
start "A股看板服务 - 关掉本窗口即停止服务" /min /d "%HERE%dashboard" %PY% serve.py

rem 4) 等端口就绪并打开
for /l %%i in (1,1,25) do (
  timeout /t 1 >nul
  if exist "%PORTFILE%" (
    set /p P=<"%PORTFILE%"
    powershell -NoProfile -ExecutionPolicy Bypass -Command "try{(Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 'http://127.0.0.1:!P!/api/ping')|Out-Null;exit 0}catch{exit 1}" >nul 2>nul
    if not errorlevel 1 (
      start "" "http://127.0.0.1:!P!/index.html"
      exit /b 0
    )
  )
)

echo.
echo [失败] 服务没有起来。请截图此窗口发给维护者，或手动执行：
echo     cd /d "%HERE%dashboard"
echo     %PY% serve.py
pause
exit /b 1

:nopython
echo.
echo [失败] 没有找到 Python。请安装 Python 3 并勾选 "Add python.exe to PATH"。
echo 下载：https://www.python.org/downloads/windows/
pause
exit /b 1
