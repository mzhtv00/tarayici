@echo off
setlocal
title Tarayici - Sunum
set "ROOT=%~dp0"
if exist "%~dp0tarayici\sunum.ps1" set "ROOT=%~dp0tarayici\"
if not exist "%ROOT%sunum.ps1" (
  echo Tarayici klasoru bulunamadi.
  pause
  exit /b 1
)
pushd "%ROOT%" || exit /b 1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\sunum.ps1" -OpenBrowser
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" (
  echo Kontrol tamamlanamadi. Yukaridaki mesaji inceleyin.
  pause
) else (
  powershell.exe -NoProfile -Command "Start-Sleep -Seconds 3"
)
exit /b %RESULT%
