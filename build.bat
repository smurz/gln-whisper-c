@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "MODE=%~1"
if "%MODE%"=="" set "MODE=avx2"

where cl.exe >nul 2>&1
if !ERRORLEVEL!==0 goto :dispatch

:: Auto-locate MSVC cl.exe via vswhere
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath 2^>nul`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo Could not locate Visual Studio. Run from x64 Native Tools Command Prompt for VS.
    exit /b 1
)

if exist "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" (
    call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
    where cl.exe >nul 2>&1 && goto :dispatch
)

:: Fallback: direct MSVC + ScopeCppSDK + Windows Kits discovery
for /f "delims=" %%d in ('dir /b /ad /o-n "%VSDIR%\VC\Tools\MSVC" 2^>nul') do if not defined MSVCVER set "MSVCVER=%%d"
for /f "delims=" %%d in ('dir /b /ad /o-n "%ProgramFiles(x86)%\Windows Kits\10\Include" 2^>nul') do if not defined SDKVER set "SDKVER=%%d"
set "MSVC=%VSDIR%\VC\Tools\MSVC\%MSVCVER%"
set "SCOPE=%VSDIR%\SDK\ScopeCppSDK\vc15\VC"
set "SDK=%ProgramFiles(x86)%\Windows Kits\10"
set "PATH=%MSVC%\bin\Hostx64\x64;%PATH%"
set "INCLUDE=%MSVC%\include;%SCOPE%\include;%SDK%\Include\%SDKVER%\ucrt;%SDK%\Include\%SDKVER%\shared;%SDK%\Include\%SDKVER%\um"
set "LIB=%MSVC%\lib\x64;%SCOPE%\lib\amd64;%SCOPE%\lib;%SDK%\Lib\%SDKVER%\ucrt\x64;%SDK%\Lib\%SDKVER%\um\x64"

:dispatch
if /I "%MODE%"=="avx2" goto :build_avx2
if /I "%MODE%"=="portable" goto :build_portable
if /I "%MODE%"=="all" goto :build_all
echo Usage: build.bat [avx2 ^| portable ^| all]
exit /b 1

:build_avx2
cl /nologo /O2 /arch:AVX2 /fp:fast /W3 /WX gln_whisper.c /Fe:gln_whisper.exe
if !ERRORLEVEL! NEQ 0 exit /b !ERRORLEVEL!
del /q gln_whisper.obj 2>nul
echo Built gln_whisper.exe [AVX2+FMA+F16C] successfully.
exit /b 0

:build_portable
cl /nologo /O2 /fp:fast /W3 /WX gln_whisper.c /Fe:gln_whisper-portable.exe
if !ERRORLEVEL! NEQ 0 exit /b !ERRORLEVEL!
del /q gln_whisper.obj 2>nul
echo Built gln_whisper-portable.exe [x86_64-Portable] successfully.
exit /b 0

:build_all
cl /nologo /O2 /arch:AVX2 /fp:fast /W3 /WX gln_whisper.c /Fe:gln_whisper.exe
if !ERRORLEVEL! NEQ 0 exit /b !ERRORLEVEL!
cl /nologo /O2 /fp:fast /W3 /WX gln_whisper.c /Fe:gln_whisper-portable.exe
if !ERRORLEVEL! NEQ 0 exit /b !ERRORLEVEL!
del /q gln_whisper.obj 2>nul
echo Built gln_whisper.exe and gln_whisper-portable.exe successfully.
exit /b 0
