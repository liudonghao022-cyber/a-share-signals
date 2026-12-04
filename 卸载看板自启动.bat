@echo off
chcp 936 >nul
schtasks /delete /tn "AStock_Dashboard_Server" /f
if errorlevel 1 echo （没有找到该任务，可能未安装）
echo 已删除开机自启任务。若服务仍在运行，可在任务管理器结束 pythonw.exe。
pause
