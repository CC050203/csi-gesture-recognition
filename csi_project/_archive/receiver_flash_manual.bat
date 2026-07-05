@echo off
chcp 65001 >nul

set "ESPTOOL=D:\ESP\expressid5.1.4\python_env\idf5.1_py3.11_env\Scripts\python.exe"
set "ESPTOOL_PY=D:\ESP\v5.1.4\esp-idf\components\esptool_py\esptool\esptool.py"

cd /d "%~dp0"

echo ================================
echo  ESP32-S3 Manual Flash
echo ================================
echo.
echo  1. UNPLUG USB
echo  2. HOLD BOOT, PLUG USB
echo  3. PRESS RESET, WAIT 2s, RELEASE BOOT
echo  4. Press any key...
pause

echo.
echo  [1/3] Erasing flash...
%ESPTOOL% %ESPTOOL_PY% --chip esp32s3 -p COM10 -b 921600 erase_flash
echo Exit: %ERRORLEVEL%

echo.
echo  [2/3] Flash bootloader...
%ESPTOOL% %ESPTOOL_PY% --chip esp32s3 -p COM10 -b 921600 --before=no_reset --after=no_reset write_flash --flash_mode dio --flash_freq 80m --flash_size 8MB 0x0 build\bootloader\bootloader.bin
echo Exit: %ERRORLEVEL%

echo.
echo  [3/3] Flash partition...
%ESPTOOL% %ESPTOOL_PY% --chip esp32s3 -p COM10 -b 921600 --before=no_reset --after=no_reset write_flash --flash_mode dio --flash_freq 80m --flash_size 8MB 0x8000 build\partition_table\partition-table.bin
echo Exit: %ERRORLEVEL%

echo.
echo  [4/4] Flash app (--no-stub to avoid CH340 timeout)...
%ESPTOOL% %ESPTOOL_PY% --chip esp32s3 -p COM10 -b 921600 --before=no_reset --after=no_reset --no-stub write_flash --flash_mode dio --flash_freq 80m --flash_size 8MB 0x10000 build\csi_receiver.bin
echo Exit: %ERRORLEVEL%

echo.
echo ================================
echo  Done! Press RESET to run.
echo ================================
pause
