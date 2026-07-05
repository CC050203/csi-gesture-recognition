@echo off
chcp 65001 >nul

set "IDF_PATH=D:\ESP\v5.1.4\esp-idf"
set "ESPTOOL=D:\ESP\expressid5.1.4\python_env\idf5.1_py3.11_env\Scripts\python.exe "%IDF_PATH%\tools\esptool_py\esptool\esptool.py""

cd /d "%~dp0"

echo ================================
echo  MANUAL FLASH - esptool.py direct
echo ================================
echo.
echo  Make sure ESP32-S3 is in DOWNLOAD MODE:
echo  1. UNPLUG USB
echo  2. HOLD BOOT, PLUG USB
echo  3. PRESS RESET, WAIT 2s, RELEASE BOOT
echo.
pause

echo.
echo  Step 1: Erase flash (may take 30s)...
echo.
%ESPTOOL% --chip esp32s3 -p COM10 -b 115200 erase_flash

echo.
echo  Step 2: Flash bootloader...
echo.
%ESPTOOL% --chip esp32s3 -p COM10 -b 115200 --before=no_reset --after=hard_reset write_flash --flash_mode dio --flash_freq 80m --flash_size 2MB 0x0 build\bootloader\bootloader.bin

echo.
echo  Step 3: Flash partition table...
echo.
%ESPTOOL% --chip esp32s3 -p COM10 -b 115200 --before=no_reset --after=no_reset write_flash --flash_mode dio --flash_freq 80m --flash_size 2MB 0x8000 build\partition_table\partition-table.bin

echo.
echo  Step 4: Flash app (--no-stub to avoid CH340 timeout)...
echo.
%ESPTOOL% --chip esp32s3 -p COM10 -b 115200 --before=no_reset --after=no_reset --no-stub write_flash --flash_mode dio --flash_freq 80m --flash_size 2MB 0x10000 build\csi_receiver.bin

echo.
echo ================================
echo  Done. Press RESET button to run.
echo ================================
echo.
pause
