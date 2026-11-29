@echo off
title Entrainement DIDAMIND - NE PAS FERMER CETTE FENETRE
cd /d "%~dp0"
set PY=C:\Users\LENOVO\AppData\Local\Programs\Python\Python313\python.exe
if not exist "%PY%" set PY=python
echo.
echo  Entrainement du modele DIDAMIND (4 classes)
echo  - Gardez le chargeur branche et cette fenetre ouverte.
echo  - Si le PC s'eteint, relancez ce fichier : l'entrainement reprend tout seul.
echo.
"%PY%" -u train_custom.py
echo.
echo  Termine. Vous pouvez fermer cette fenetre.
pause
