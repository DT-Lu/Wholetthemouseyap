@echo off
REM Double-click to write manifest.csv for compare_batches: select the folder that holds one subfolder per batch.
REM The same file name in both batch folders is read as the same mouse (paired). Options: see scripts\make_manifest.jl
cd /d "%~dp0"
julia --project="%~dp0." "%~dp0scripts\make_manifest.jl" %*
echo.
pause
