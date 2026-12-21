@echo off
REM Double-click to compare two batches of recordings: file selector windows open for batch A and B.
REM For mouse IDs (paired design), run from a terminal: julia --project=. scripts\compare_batches.jl manifest.csv
cd /d "%~dp0"
julia --project="%~dp0." "%~dp0scripts\compare_batches.jl"
echo.
pause
