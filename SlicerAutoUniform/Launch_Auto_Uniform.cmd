@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Launch_Auto_Uniform.ps1" %*
if errorlevel 1 pause
