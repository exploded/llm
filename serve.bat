@echo off
REM Start the toy LLM dashboard.
REM
REM The dashboard is the whole interface. Corpora, training, tokenizers, the
REM tokenizer study, fine-tuning a chat model, checkpoints and generation are all
REM done from the browser — there is nothing to configure on the command line.
REM
REM   serve.bat                     open the UI on :8080
REM   set PORT=9000 && serve.bat    move it elsewhere
REM   set NOBROWSER=1 && serve.bat  do not open a browser
REM
REM Anything you pass is appended to the server's own flags:
REM
REM   serve.bat -corpus-dir data -runs-dir models

setlocal enabledelayedexpansion
pushd "%~dp0"

if "%PORT%"=="" set PORT=8080
set "ARGS=%*"

REM Passing -addr moves the dashboard somewhere this script cannot predict, so the
REM banner and the browser launch stand down rather than point at the wrong port.
REM Set PORT instead to move it and keep both working.
set ADDRSET=
echo.%* | findstr /i /c:"-addr" >nul && set ADDRSET=1

where go >nul 2>&1
if errorlevel 1 (
  echo serve: Go is not on PATH. Install it from go.dev/dl, or open a new terminal.
  popd
  exit /b 1
)

REM Open the dashboard once the port is actually accepting connections rather than
REM after a fixed sleep: the first run has to compile, and a browser opened too
REM early just shows a connection error.
if not "%NOBROWSER%"=="1" if not defined ADDRSET start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 240;$i++){try{$c=New-Object Net.Sockets.TcpClient('localhost',%PORT%);$c.Close();Start-Process 'http://localhost:%PORT%/';break}catch{Start-Sleep -Milliseconds 500}}"

echo.
if defined ADDRSET (echo   dashboard  on the -addr you passed) else (echo   dashboard  http://localhost:%PORT%)
if not "%ARGS%"=="" echo   arguments  !ARGS!
echo.
echo   No corpus yet? The Corpora page will fetch or generate one.
echo   Ctrl-C stops the server.
echo.

if defined ADDRSET (
  go run ./cmd/serve !ARGS!
) else (
  go run ./cmd/serve -addr :%PORT% !ARGS!
)

popd
endlocal
