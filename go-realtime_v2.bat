@echo off
setlocal
rem ============================================================
rem RVC Realtime v2 独立实时变声启动脚本 - 强制纯 CPU 优化
rem 参考 go-realtime_gui.bat / go-webui.bat / go-edgervc.bat 设置
rem ============================================================

set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"
set "PATH=%SCRIPT_DIR%\runtime;%PATH%"
set "GRADIO_ANALYTICS_ENABLED=False"
set "NO_PROXY=localhost,127.0.0.1,::1,%NO_PROXY%"

rem 全局强制 Python 使用 UTF-8 编码
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

rem 强制关闭 CUDA 与 DirectML，使用纯 CPU 推理
set "CUDA_VISIBLE_DEVICES=-1"
set "DIRECTML_DISABLE=1"

rem 强制关闭 CUDA Graph（CPU 模式不需要）
set "RVC_CUDA_GRAPH=0"

rem CPU 线程优化：i7-13620H 实测 6 线程优于 12 线程
set "OMP_NUM_THREADS=6"
set "MKL_NUM_THREADS=6"
set "OPENBLAS_NUM_THREADS=6"
set "VECLIB_MAXIMUM_THREADS=6"
set "NUMEXPR_NUM_THREADS=6"

echo ========================================
echo   RVC Realtime v2 (独立实时变声)
echo   模式: 纯 CPU 推理
echo   GPU 加速: 已关闭 (CUDA / DirectML disabled)
echo   CUDA Graph: 已关闭
echo   线程数: 6 (OMP/MKL/OPENBLAS，实测优于 12)
echo ========================================
echo.
chcp 65001 >nul

rem 用 /affinity FFF 把进程绑定到前 12 个逻辑处理器（P 核）
start /affinity FFF runtime\python.exe -I realtime_v2.pyi
if errorlevel 1 pause
pause