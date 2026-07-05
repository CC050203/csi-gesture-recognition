@echo off
chcp 65001 >nul

set "IDF_PATH=D:\ESP\v5.1.4\esp-idf"
set "IDF_TOOLS_PATH=D:\ESP\expressid5.1.4"
set "PATH=D:\ESP\expressid5.1.4\python_env\idf5.1_py3.11_env\Scripts;D:\ESP\expressid5.1.4\tools\cmake\3.24.0\bin;D:\ESP\expressid5.1.4\tools\ninja\1.10.2;D:\ESP\v5.1.4\esp-idf\tools;%PATH%"
set "PATH=D:\ESP\expressid5.1.4\tools\xtensa-esp32s3-elf\esp-12.2.0_20230208\xtensa-esp32s3-elf\bin;%PATH%"

rem 禁用 ccache：中文用户名导致 %LOCALAPPDATA% 路径乱码，ccache 无法创建临时目录
set "IDF_CCACHE_ENABLE=0"

cd /d "%~dp0"

echo.
echo ========================================
echo  烧录到 COM10 (波特率 115200)
echo ========================================
echo.

python "%IDF_PATH%\tools\idf.py" flash -p COM10 -b 115200
echo.
echo ========================================
echo  烧录退出码: %ERRORLEVEL%
echo ========================================
pause
