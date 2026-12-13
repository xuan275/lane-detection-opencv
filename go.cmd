@echo off
rem go.cmd - launcher for lane-mine (works under PowerShell Restricted policy)
rem usage:
rem   go.cmd env            -> environment self-check
rem   go.cmd calibrate      -> step 1
rem   go.cmd threshold      -> step 2
rem   go.cmd warp           -> step 3
rem   go.cmd fit            -> step 4
rem   go.cmd physics        -> step 5
rem   go.cmd pipeline [n]   -> step 6 (n frames, default 300)
rem   go.cmd sweep          -> parameter experiments
rem   go.cmd summary        -> all numbers in one table
rem   go.cmd all            -> run every step in order, then summary
rem   go.cmd check 2        -> grading for step 2
rem   go.cmd pick           -> click to get four perspective points
setlocal
set "ROOT=%~dp0"

if /I "%1"=="check" goto docheck
if /I "%1"=="pick" goto dopick
if /I "%1"=="all" goto doall
if "%1"=="" goto usage

if /I "%1"=="env" goto env

if not exist "%ROOT%src\%1.py" goto nosuch
if /I "%1"=="pipeline" (
    if "%2"=="" (python "%ROOT%src\pipeline.py" 300) else (python "%ROOT%src\pipeline.py" %2)
    exit /b %errorlevel%
)
python "%ROOT%src\%1.py"
exit /b %errorlevel%

:env
python "%ROOT%src\env_check.py"
exit /b %errorlevel%

:doall
echo [1/8] calibrate
python "%ROOT%src\calibrate.py" || goto fail
echo [2/8] threshold
python "%ROOT%src\threshold.py" || goto fail
echo [3/8] warp
python "%ROOT%src\warp.py" || goto fail
echo [4/8] fit
python "%ROOT%src\fit.py" || goto fail
echo [5/8] physics
python "%ROOT%src\physics.py" || goto fail
echo [6/8] pipeline (300 frames)
python "%ROOT%src\pipeline.py" 300 || goto fail
echo [7/8] sweep
python "%ROOT%src\sweep.py" || goto fail
echo [8/8] summary
python "%ROOT%src\summary.py" || goto fail
echo.
echo all done.
exit /b 0

:fail
echo.
echo stopped at a failing step, exit code %errorlevel%
exit /b 1

:dopick
python "%ROOT%tools\pick_points.py" %2 %3
exit /b %errorlevel%

:docheck
if "%2"=="" (
    python "%ROOT%check.py" --step 1
) else (
    python "%ROOT%check.py" --step %2
)
exit /b %errorlevel%

:nosuch
echo no such script: src\%1.py
echo available: env calibrate threshold warp fit physics pipeline sweep summary all
exit /b 2

:usage
echo usage: go.cmd ^<env^|calibrate^|threshold^|warp^|fit^|physics^|pipeline^|sweep^|summary^|all^>
echo        go.cmd check ^<1..6^>
echo        go.cmd pick
exit /b 2
