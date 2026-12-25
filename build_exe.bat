@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/2] installing build dependency (pyinstaller)...
python -m pip install pyinstaller
if errorlevel 1 goto :fail
echo [2/2] building with PyInstaller (--clean)...
python -m PyInstaller --noconfirm --clean yolo_studio.spec
if errorlevel 1 goto :fail
echo Build complete: dist\YOLO实时识别\YOLO实时识别.exe
pause
exit /b 0
:fail
echo Build failed.
pause
exit /b 1
