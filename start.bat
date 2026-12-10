@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo CardioLens est accessible sur ce PC : http://127.0.0.1:8000
echo Pour les autres appareils du meme reseau Wi-Fi/LAN :
echo 1. Sur ce PC, lancez ipconfig et reperez son adresse IPv4 privee.
echo 2. Ouvrez http://ADRESSE-IP:8000 depuis le telephone ou l'autre ordinateur.
echo 3. Autorisez Python/Uvicorn dans le pare-feu Windows uniquement sur les reseaux prives.
echo Ne configurez pas de redirection de port vers Internet.
echo.
.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000
:failed
pause
