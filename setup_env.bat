@echo off
rem =============================================================================
rem  SAXSEV 3 - установка всего нужного и ярлык запуска (Windows 10/11).
rem
rem  Что делает этот файл, по шагам:
rem   1. Ищет conda (Miniforge, Miniconda или Anaconda). Если не находит, скачивает
rem      установщик Miniforge с github.com и ставит его в папку пользователя
rem      (%USERPROFILE%\miniforge3) - без прав администратора и без изменения PATH.
rem   2. Создаёт (или обновляет) отдельное окружение saxsev3: Python 3.8 и закреплённые
rem      версии библиотек (вместе с PyQt5) из файла environment-py38.yml рядом с этим файлом.
rem   3. Создаёт run_saxsev3.bat (запуск мастера) и ярлык "SAXSEV 3" на рабочем столе.
rem  Повторный запуск безопасен: уже сделанные шаги просто проверяются.
rem =============================================================================
chcp 65001 >nul
setlocal EnableExtensions
set "ENV_NAME=saxsev3"
set "HERE=%~dp0"
set "CONDA_EXE="

rem --- 1. поиск conda ---------------------------------------------------------
for %%D in ("%USERPROFILE%\miniforge3" "%USERPROFILE%\mambaforge" "%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniforge3" "C:\ProgramData\miniforge3" "C:\ProgramData\miniconda3" "C:\ProgramData\anaconda3") do (
    if not defined CONDA_EXE if exist "%%~D\Scripts\conda.exe" set "CONDA_EXE=%%~D\Scripts\conda.exe"
)
if not defined CONDA_EXE (
    for /f "delims=" %%C in ('where conda.exe 2^>nul') do if not defined CONDA_EXE set "CONDA_EXE=%%C"
)
if not defined CONDA_EXE (
    echo conda не найдена: скачиваю Miniforge ...
    curl -L --fail -o "%TEMP%\Miniforge3-Windows-x86_64.exe" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe
    if errorlevel 1 (
        echo Не удалось скачать Miniforge. Скачайте вручную с https://github.com/conda-forge/miniforge
        echo и запустите этот файл ещё раз.
        pause
        exit /b 1
    )
    echo Устанавливаю Miniforge в %USERPROFILE%\miniforge3 ...
    start /wait "" "%TEMP%\Miniforge3-Windows-x86_64.exe" /InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=%USERPROFILE%\miniforge3
    set "CONDA_EXE=%USERPROFILE%\miniforge3\Scripts\conda.exe"
)
if not exist "%CONDA_EXE%" (
    echo Ошибка: conda не установилась ^(%CONDA_EXE%^).
    pause
    exit /b 1
)
for %%P in ("%CONDA_EXE%\..\..") do set "CONDA_ROOT=%%~fP"
echo conda: %CONDA_EXE%

rem --- 2. окружение saxsev3 -----------------------------------------------------
if exist "%CONDA_ROOT%\envs\%ENV_NAME%\python.exe" (
    echo Окружение %ENV_NAME% уже есть: проверяю версии библиотек ...
    call "%CONDA_EXE%" env update -n %ENV_NAME% -f "%HERE%environment-py38.yml" --prune
) else (
    echo Создаю окружение %ENV_NAME% ^(Python 3.8^) ...
    call "%CONDA_EXE%" env create -n %ENV_NAME% -f "%HERE%environment-py38.yml"
)
if not exist "%CONDA_ROOT%\envs\%ENV_NAME%\pythonw.exe" (
    echo Ошибка: окружение %ENV_NAME% не создано. Сообщения conda - выше.
    pause
    exit /b 1
)
"%CONDA_ROOT%\envs\%ENV_NAME%\python.exe" -c "import numpy, scipy, matplotlib; from PyQt5 import QtCore, QtWidgets; print('проверка библиотек: numpy', numpy.__version__, 'scipy', scipy.__version__, 'matplotlib', matplotlib.__version__, 'PyQt5', QtCore.PYQT_VERSION_STR)"
if errorlevel 1 (
    echo Ошибка: библиотеки не импортируются.
    pause
    exit /b 1
)

rem --- 3. файл запуска и ярлык ----------------------------------------------------
> "%HERE%run_saxsev3.bat" (
    echo @echo off
    echo cd /d "%%~dp0"
    echo start "" "%CONDA_ROOT%\envs\%ENV_NAME%\pythonw.exe" -m saxsev2
)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s = (New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop') + '\SAXSEV 3.lnk'); $s.TargetPath = '%HERE%run_saxsev3.bat'; $s.WorkingDirectory = '%HERE%'; $s.Save()"
echo.
echo Готово. Мастер запускается ярлыком "SAXSEV 3" на рабочем столе или файлом run_saxsev3.bat.
pause
endlocal
