@echo off
rem Makes a Python environment inside the program folder and installs what training needs (about 3 to 4 GB).
cd /d "%~dp0"
if not exist env\Scripts\python.exe python -m venv env
if errorlevel 1 (echo Python 3.11 or newer is needed: https://python.org & pause & exit /b 1)
env\Scripts\python.exe -m pip install --upgrade pip
env\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (echo PyTorch did not install. & pause & exit /b 1)
env\Scripts\python.exe -m pip install -r requirements-train.txt
if errorlevel 1 (echo Some libraries did not install. & pause & exit /b 1)
if not exist corpus\ordinary.jsonl env\Scripts\python.exe corpus\make_ordinary.py
if not exist settings.local.json echo {"python": {"train": "env/Scripts/python.exe", "qwen4": "env/Scripts/python.exe"}}> settings.local.json
echo Done. Start the program with start.cmd
pause
