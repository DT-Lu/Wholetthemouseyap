@echo off
REM Double-click: choose a results folder (bouts_out or compare_...), get bout check plots in <folder>\plots.
cd /d "%~dp0"
julia --project="%~dp0." "%~dp0scripts\plot_bouts.jl"
echo.
pause
