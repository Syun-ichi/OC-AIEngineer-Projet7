# Dockerfile optimisé pour l'API
FROM python:3.11-slim

WORKDIR /app

ARG APPLICATIONINSIGHTS_CONNECTION_STRING=XYZ
ENV APPLICATIONINSIGHTS_CONNECTION_STRING=${APPLICATIONINSIGHTS_CONNECTION_STRING}

# Copier uniquement requirements.txt d'abord (pour le cache Docker)
COPY . .

# Installer les dépendances Python
RUN pip install --no-cache-dir -r requirements.txt

# Port
EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')"

# Commande
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

