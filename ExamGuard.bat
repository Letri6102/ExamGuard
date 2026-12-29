@echo off
chcp 65001 >nul
setlocal EnableExtensions
title ExamGuard
rem Nhấn đúp file này để khởi động ExamGuard và mở trình duyệt (bản Windows của ExamGuard.command).
rem Lần đầu tự cài môi trường Python và build giao diện (mất vài phút); các lần sau chỉ build lại
rem giao diện khi mã nguồn frontend mới hơn bản build. Đóng cửa sổ này hoặc bấm Ctrl+C để tắt server.
rem
rem Đổi cổng, hoặc mở cho máy khác trong mạng LAN (camera vẫn chỉ chạy trên localhost/https):
rem   set PORT=8200
rem   set HOST=0.0.0.0
rem   ExamGuard.bat

if not defined PORT set "PORT=8100"
if not defined HOST set "HOST=127.0.0.1"
set "URL=http://localhost:%PORT%"
rem Kiểm tra sức khỏe gọi thẳng IPv4: trên Windows "localhost" thử ::1 trước, bị từ chối mất ~2 giây mới lùi về 127.0.0.1.
set "HEALTH=http://127.0.0.1:%PORT%/api/health"
set "ROOT=%~dp0"
set "ROOT=%ROOT:~0,-1%"
set "BACKEND=%ROOT%\backend"
set "FRONTEND=%ROOT%\frontend"
set "PY=%BACKEND%\.venv\Scripts\python.exe"

cd /d "%ROOT%"
if errorlevel 1 set "MSG=Không vào được thư mục %ROOT%"& goto :fail

rem Server đã chạy sẵn thì chỉ mở trình duyệt.
curl.exe -fsS -m 3 "%HEALTH%" >nul 2>&1
if not errorlevel 1 goto :already
powershell -NoProfile -Command "if (Get-NetTCPConnection -State Listen -LocalPort %PORT% -ErrorAction SilentlyContinue) { exit 1 }"
if errorlevel 1 set "MSG=Cổng %PORT% đang bị chương trình khác dùng. Tắt chương trình đó, hoặc gõ set PORT=8200 rồi chạy lại file này trong cửa sổ đó."& goto :fail

rem 1. Môi trường Python ở backend\.venv.
"%PY%" -c "import uvicorn, fastapi" >nul 2>&1
if not errorlevel 1 goto :frontend
call :say "Cài môi trường Python (chỉ lần đầu)"
if exist "%PY%" goto :pip
set "BASEPY="
for %%V in (3.11 3.10 3.12) do if not defined BASEPY py -%%V -c "pass" >nul 2>&1 && set "BASEPY=py -%%V"
if not defined BASEPY python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "BASEPY=python"
if not defined BASEPY set "MSG=Không tìm thấy Python 3.10 trở lên. Cài từ https://www.python.org/downloads/ rồi chạy lại."& goto :fail
%BASEPY% -m venv "%BACKEND%\.venv"
if errorlevel 1 set "MSG=Tạo môi trường Python thất bại"& goto :fail
:pip
"%PY%" -m pip install -q --upgrade pip
"%PY%" -m pip install -r "%BACKEND%\requirements.txt"
if errorlevel 1 set "MSG=Cài thư viện Python thất bại"& goto :fail

rem 2. Giao diện: build khi chưa có hoặc mã nguồn mới hơn bản build.
:frontend
set "NEED_BUILD=0"
if not exist "%FRONTEND%\dist\index.html" set "NEED_BUILD=1"
if "%NEED_BUILD%"=="0" powershell -NoProfile -Command "$d = (Get-Item -LiteralPath '%FRONTEND%\dist\index.html').LastWriteTime; $n = Get-ChildItem -LiteralPath '%FRONTEND%\src','%FRONTEND%\index.html','%FRONTEND%\package.json','%FRONTEND%\vite.config.ts' -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.LastWriteTime -gt $d } | Select-Object -First 1; if ($n) { exit 1 }"
if errorlevel 1 set "NEED_BUILD=1"
if "%NEED_BUILD%"=="0" goto :server
where npm >nul 2>&1
if errorlevel 1 set "MSG=Không tìm thấy npm. Cài Node.js 20 trở lên từ https://nodejs.org rồi chạy lại."& goto :fail
cd /d "%FRONTEND%"
if exist node_modules goto :build
call :say "Cài thư viện giao diện (chỉ lần đầu)"
call npm install
if errorlevel 1 set "MSG=npm install thất bại"& goto :fail
:build
call :say "Build giao diện"
call npm run build
if errorlevel 1 set "MSG=Build giao diện thất bại, xem lỗi ở trên"& goto :fail

rem 3. Chạy server; một tiến trình nền mở trình duyệt khi /api/health trả lời (chờ tối đa 60 giây).
:server
call :say "Khởi động ExamGuard ở %URL%"
start "" /b powershell -NoProfile -Command "$ProgressPreference = 'SilentlyContinue'; for ($i = 0; $i -lt 120; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 '%HEALTH%' | Out-Null; Start-Process '%URL%'; break } catch { Start-Sleep -Milliseconds 500 } }"
if exist "%ROOT%\TAI_KHOAN_TEST.txt" echo    Tài khoản thử: xem TAI_KHOAN_TEST.txt
if not exist "%ROOT%\TAI_KHOAN_TEST.txt" echo    Tài khoản quản trị: xem backend\data\admin_password.txt
echo    Đóng cửa sổ này hoặc bấm Ctrl+C để tắt server.
echo.
cd /d "%BACKEND%"
"%PY%" -m uvicorn app.main:app --host %HOST% --port %PORT%
echo.
echo Server đã dừng.
pause
exit /b 0

:already
call :say "ExamGuard đang chạy sẵn ở %URL%"
start "" "%URL%"
exit /b 0

:say
echo.
echo ==^> %~1
exit /b 0

:fail
echo.
echo LỖI: %MSG%
echo.
pause
exit /b 1
