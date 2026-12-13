@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 WebGPU / WebGL2 实时机械臂流固耦合仿真...
python server.py 8765
pause
