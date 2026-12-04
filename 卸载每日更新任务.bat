@echo off
chcp 65001 >nul
schtasks /Delete /TN "A股_每日选股更新" /F
if errorlevel 1 (
  echo 没有找到该计划任务（或需要管理员权限）。
) else (
  echo 已删除计划任务「A股_每日选股更新」。
)
pause
