@echo off
rem The program without your data and without this PC's paths, ready to copy to another PC.
cd /d "%~dp0"
if exist finetuner-portable.zip del finetuner-portable.zip
tar -a -cf finetuner-portable.zip --exclude=./.git --exclude=./.public-release --exclude=./models --exclude=./corpora --exclude=./tokenizers --exclude=./settings.json --exclude=./.env --exclude=./data --exclude=./saved --exclude=./env --exclude=./vendor --exclude=./settings.local.json --exclude=*.log --exclude=__pycache__ --exclude=finetuner-portable.zip .
echo Made finetuner-portable.zip
pause
