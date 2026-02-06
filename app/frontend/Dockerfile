# Dockerfile optimisé pour l'interface Streamlit
FROM python:3.11-slim

WORKDIR /app

# Copier et installer uniquement les dépendances nécessaires pour Streamlit
COPY . .
RUN pip install --no-cache-dir -r requirements.txt

# Variables d'environnement
ENV PYTHONUNBUFFERED=1

# Port
EXPOSE 8501

# Commande
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]

