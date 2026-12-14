@echo off
REM Double-click to compare two recordings: file selector windows open for A and B.
cd /d "%~dp0"
julia --project="%~dp0." "%~dp0scripts\compare_h5.jl"
echo.
pause
