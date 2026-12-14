@echo off
REM Double-click: select .jld and/or .h5 files (paired by name), get bouts from the annotated syllables.
cd /d "%~dp0"
julia --project="%~dp0." "%~dp0scripts\bouts_from_jld.jl"
echo.
pause
