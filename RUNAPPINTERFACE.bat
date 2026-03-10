@echo off

REM Initialize conda
call "%USERPROFILE%\anaconda3\Scripts\activate.bat"

REM Activate environment
call conda activate bball

REM Start the python app
start cmd /k python interface/app.py

REM Wait a bit so the server has time to start
timeout /t 3 >nul

REM Open browser
start http://127.0.0.1:5000