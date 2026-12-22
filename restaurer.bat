@echo off
setlocal
chcp 65001 >nul
set "PYTHONPATH=%~dp0src"
python -m clip_restorer %*
