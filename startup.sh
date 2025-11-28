#!/bin/bash

# Script de démarrage pour Azure Web App
# Azure Web App utilise ce script pour démarrer l'application

# Azure Web App expose le port via la variable d'environnement PORT
PORT=${PORT:-8000}

# Démarrer l'API FastAPI avec uvicorn
# Azure détecte automatiquement ce script et l'exécute au démarrage
uvicorn app.api.main:app \
    --host 0.0.0.0 \
    --port $PORT \
    --workers 2 \
    --log-level info

