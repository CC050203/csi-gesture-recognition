@echo off
chcp 65001 >nul

set "IDF_PATH=D:\ESP\v5.1.4\esp-idf"
set "PYTHON_EXE=D:\ESP\expressid5.1.4\python_env\idf5.1_py3.11_env\Scripts\python.exe"
set "ESPTOOL=D:\ESP\v5.1.4\esp-idf\components\esptool_py\esptool\esptool.py"

cd /d "%~dp0"

echo.
echo ========================================
echo  直接用esptool烧录 (防复位模式)
echo   COM10, 115200 baud
echo ========================================
echo.

%PYTHON_EXE% %ESPTOOL% ^
  --chip esp32s3 ^
  -p COM10 ^
  -b 115200 ^
  --before=default_reset ^
  --after=no_reset ^
  write_flash ^
  --flash_mode dio ^
  --flash_freq 80m ^
  --flash_size 2MB ^
  0x0 build\bootloader\bootloader.bin ^
  0x8000 build\partition_table\partition-table.bin ^
  0x10000 build\csi_receiver.bin

echo.
echo 退出码: %ERRORLEVEL%
pause
