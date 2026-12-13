@echo off
rem Double-click to install everything inside Ubuntu (WSL). Ubuntu must already be installed.
cd /d "%~dp0.."
wsl -e bash -lc "bash setup/setup-all.sh"
pause
