@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
set "SCRIPT=%ROOT%scripts\daily_update.py"
set "SYSPY=%ROOT%..\python.exe"

for /f "delims=" %%i in ('where python 2^>nul') do (
  set "PY=%%i"
  goto :found
)
echo [错误] 找不到 python，请先安装 Python 并加入 PATH。
pause
exit /b 1

:found
echo Python : %PY%
echo 脚本   : %SCRIPT%
echo 计划   : 每天 15:30（A股收盘后）
schtasks /Create /SC DAILY /ST 15:30 /TN "A股_每日选股更新" /TR "\"%PY%\" \"%SCRIPT%\"" /F
if errorlevel 1 (
  echo.
  echo 创建失败：可能需要以管理员身份运行本文件。
) else (
  echo.
  echo 已创建计划任务「A股_每日选股更新」，每天 15:30 自动抓数据并重算信号。
  echo 手动试跑一次： schtasks /Run /TN "A股_每日选股更新"
)
pause
