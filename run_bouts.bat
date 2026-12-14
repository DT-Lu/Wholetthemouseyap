@echo off
REM Double-click: select .jld annotation files, get bouts from their syllable timestamps.
cd /d "%~dp0"
julia --project="%~dp0." "%~dp0scripts\bouts_from_jld.jl"
echo.
pause
