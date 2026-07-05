@echo off
chcp 65001 > nul
echo ================================================
echo   烧录 CSI 接收节点 到 ESP32-S3
echo ================================================
echo.
echo 请确认：板子已通过USB连接，COM口为 COM10
echo 如果COM口不对，用记事本打开此文件修改 COM10
echo.
set COM=COM10
set ESPTOOL=D:\ESP\expressid5.1.4\python_env\idf5.1_py3.11_env\Scripts\python.exe D:\ESP\v5.1.4\esp-idf\components\esptool_py\esptool\esptool.py
set BUILD=D:\ESP\csi_project\receiver\build

%ESPTOOL% -p %COM% -b 115200 --before default_reset --after hard_reset --chip esp32s3 write_flash --flash_mode dio --flash_size 16MB --flash_freq 80m ^
  0x0     %BUILD%\bootloader\bootloader.bin ^
  0x8000  %BUILD%\partition_table\partition-table.bin ^
  0x10000 %BUILD%\csi_receiver.bin

if errorlevel 1 (
    echo 烧录失败！按住BOOT键再试，或检查COM口
) else (
    echo ================================================
    echo   烧录成功！板子会自动重启
    echo   打开串口监视器查看CSI数据（波特率115200）
    echo ================================================
)
pause
