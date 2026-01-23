# Dockerfile optimisé pour l'API
FROM python:3.11-slim

WORKDIR /app

# Installer les dépendances système
# RUN apt-get update && apt-get install -y \
#     gcc \
#     g++ \
#     && rm -rf /var/lib/apt/lists/*

# Copier uniquement requirements.txt d'abord (pour le cache Docker)
COPY requirements-api.txt ./requirements-api.txt

# Installer les dépendances Python
RUN pip install --no-cache-dir -r requirements-api.txt

# Copier uniquement les fichiers nécessaires pour l'API
# Structure du package app
COPY app/__init__.py app/
COPY app/api/ app/api/

# Module ml nécessaire (preprocess.py utilisé par models.py)
COPY ml/__init__.py ml/
COPY ml/preprocess.py ml/

# Copier le modèle TFLite (inclut TextVectorization, pas besoin de tokenizer externe)
COPY text_classifier.tflite ./text_classifier.tflite

# Créer les répertoires nécessaires
RUN mkdir -p models data/processed

# Variables d'environnement
ENV PYTHONUNBUFFERED=1

# Port
EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')"

# Commande
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

