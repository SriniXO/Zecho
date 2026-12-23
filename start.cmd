@echo off
REM Zecho: start Qdrant (Docker), then the React frontend and the FastAPI backend as two
REM subprocesses in this same terminal (their logs are interleaved).
REM Start Docker Desktop first, unless .env sets QDRANT_CLOUD_URL: questions are then searched in Qdrant Cloud and
REM neither Docker nor the local Qdrant is started. Ctrl+C stops the frontend and the backend, then the Qdrant container.
REM If Windows then asks "Terminate batch job (Y/N)?", either answer is fine: everything is already stopped.
setlocal
cd /d "%~dp0"

set "ENV_NAME=rbac"
set "API_PORT=8000"
set "WEB_PORT=5173"

set "LOCAL_QDRANT=1"
if exist .env findstr /R /C:"^QDRANT_CLOUD_URL=http" .env >nul && set "LOCAL_QDRANT=0"
if "%LOCAL_QDRANT%"=="0" (
  echo [1/3] Using Qdrant Cloud from .env: Docker is not needed.
  goto qdrant_done
)

docker info >nul 2>&1
if errorlevel 1 (
  echo Docker is not running. Start Docker Desktop, then run start.cmd again.
  goto fail
)

echo [1/3] Starting Qdrant...
docker compose up -d qdrant
if errorlevel 1 goto fail
set /a TRIES=0
:wait_qdrant
curl -s -f -o nul http://localhost:6333/readyz && goto qdrant_ready
set /a TRIES+=1
if %TRIES% geq 30 (
  echo Qdrant did not become ready within 60 seconds. Check: docker compose logs qdrant
  goto fail
)
ping -n 3 127.0.0.1 >nul
goto wait_qdrant
:qdrant_ready
echo Qdrant is ready: http://localhost:6333/dashboard
:qdrant_done

for /f "delims=" %%i in ('conda info --base 2^>nul') do set "CONDA_BASE=%%i"
set "PY=%CONDA_BASE%\envs\%ENV_NAME%\python.exe"
if not exist "%PY%" (
  echo Conda env "%ENV_NAME%" not found. Create it with: conda env create -f backend\environment.yml -n %ENV_NAME%
  if "%LOCAL_QDRANT%"=="1" docker compose stop qdrant
  goto fail
)

set "HAS_NPM=1"
where npm >nul 2>&1
if errorlevel 1 (
  echo npm not found: install Node.js to run the frontend. Starting the backend only.
  set "HAS_NPM=0"
)
if "%HAS_NPM%"=="1" if not exist "frontend\node_modules" (
  echo Installing frontend packages, first run only...
  pushd frontend
  call npm install
  popd
)

echo [2/3] Starting frontend: http://localhost:%WEB_PORT%
echo [3/3] Starting backend:  http://localhost:%API_PORT%/docs
echo Ctrl+C stops everything started here.
REM Both run inside one PowerShell: the frontend as a background subprocess sharing this console
REM (Start-Process -NoNewWindow), the backend in the foreground. On Ctrl+C, "finally" kills the
REM frontend's process tree and stops Qdrant (a plain batch file would skip its remaining lines).
powershell -NoProfile -Command "$web = $null; try { if ('%HAS_NPM%' -eq '1') { $web = Start-Process -FilePath 'npm.cmd' -ArgumentList 'run','dev' -WorkingDirectory '%~dp0frontend' -NoNewWindow -PassThru }; Set-Location '%~dp0backend'; & '%PY%' -m uvicorn app.api.main:app --reload --port %API_PORT% } finally { if ($web -and -not $web.HasExited) { [Console]::WriteLine('Stopping frontend...'); taskkill /T /F /PID $web.Id 2>&1 | Out-Null }; if ('%LOCAL_QDRANT%' -eq '1') { [Console]::WriteLine('Stopping Qdrant...'); docker compose -f '%~dp0docker-compose.yml' stop qdrant } }"
exit /b 0

:fail
pause
exit /b 1
