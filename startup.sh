#!/bin/bash

# Script de démarrage pour Azure Web App
# Azure Web App utilise ce script pour démarrer l'application

# Azure Web App expose le port via la variable d'environnement PORT
PORT=${PORT:-8000}

# Logging pour le débogage
echo "Starting application on port $PORT"
echo "Python version: $(python --version)"
echo "Working directory: $(pwd)"

# Vérifier que les modèles existent
if [ -d "app/api/model" ]; then
    echo "Model directory found: app/api/model"
    ls -la app/api/model/ || true
else
    echo "WARNING: Model directory app/api/model not found"
fi

if [ -d "models" ]; then
    echo "Models directory found: models"
    ls -la models/ || true
fi

# Démarrer l'API FastAPI avec uvicorn
# Utiliser 1 worker pour le plan F1 (gratuit)
# Azure détecte automatiquement ce script et l'exécute au démarrage
exec uvicorn app.api.main:app \
    --host 0.0.0.0 \
    --port $PORT \
    --workers 1 \
    --log-level info

