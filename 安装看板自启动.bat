@echo off
chcp 936 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "HERE=%~dp0"
set "TASK=AStock_Dashboard_Server"
set "PYW=C:\Users\Mr.Liu\AppData\Local\Programs\Python\Python314\pythonw.exe"
if not exist "!PYW!" (
  for %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if exist "%%~fD\pythonw.exe" set "PYW=%%~fD\pythonw.exe"
  )
)
if not exist "!PYW!" (
  echo [失败] 找不到 pythonw.exe，请先安装 Python 3。
  pause & exit /b 1
)
echo 使用: !PYW!
echo 注册开机自启任务 !TASK! ...
schtasks /create /tn "!TASK!" /tr "\"!PYW!\" \"%HERE%dashboard\serve.py\" --no-open" /sc onlogon /rl limited /f
if errorlevel 1 (
  echo.
  echo [失败] 注册失败。请右键「以管理员身份运行」本文件。
  pause & exit /b 1
)
echo.
echo 已注册：登录 Windows 后自动在后台起看板服务（不弹浏览器）。
echo 现在立刻启动一次...
start "" /min "!PYW!" "%HERE%dashboard\serve.py" --no-open
timeout /t 4 >nul
echo.
echo 完成。以后可以直接双击 dashboard\index.html，它会自动跳到本地服务。
pause
