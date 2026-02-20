# API Air Paradis - Service de Prédiction de Sentiment

Cette partie du projet contient le code source de l'API de prédiction de sentiment pour **Air Paradis**. L'API est construite avec **FastAPI** et permet d'analyser en temps réel le sentiment associé à un tweet.

## Objectif

L'API sert d'interface entre les modèles de Machine Learning entraînés et les applications clientes (interface Streamlit, outils marketing). Elle reçoit un texte de tweet et renvoie une prédiction : sentiment positif ou négatif, avec un score de probabilité.

## Structure du dossier `app/api`

- **`main.py`** : Point d'entrée de l'application FastAPI. Définit les routes et gère le chargement du modèle au démarrage.
- **`schemas.py`** : Définition des modèles de données Pydantic pour les requêtes (input) et les réponses (output).
- **`textprocessor.py`** : Module de prétraitement du texte (nettoyage, tokenisation, suppression des stopwords) utilisé avant la prédiction.
- **`model/`** : Dossier contenant le modèle sérialisé (.keras ou .pkl) utilisé par l'API.
- **`Dockerfile`** : Fichier de configuration pour la conteneurisation de l'API.
- **`requirements.txt`** : Dépendances Python spécifiques nécessaires au fonctionnement de l'API.

## Endpoints Principaux

- **`GET /`** : Message de bienvenue et statut de l'API.
- **`GET /health`** : Vérification de l'état de santé du service.
- **`POST /predict`** : Analyse le sentiment d'un tweet.
  - *Input* : JSON `{ "text": "votre tweet ici" }`
  - *Output* : JSON contenant le sentiment, la probabilité et la version du modèle.
- **`POST /feedback`** : Permet de remonter une erreur de prédiction (utilisé pour le monitoring et l'amélioration continue via Azure Application Insights).

## Déploiement

L'API est conçue pour être déployée sur des plateformes Cloud (Azure App Service, Heroku, etc.) via Docker.

### Lancement Local (Docker)
```bash
docker build -t air-paradis-api .
docker run -p 8000:8000 air-paradis-api
```

### Lancement Local (Python)
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
L'API sera alors accessible sur `http://localhost:8000`. La documentation interactive Swagger est disponible sur `http://localhost:8000/docs`.

## Monitoring MLOps

L'API intègre le SDK Azure Monitor pour remonter des traces et des métriques vers **Azure Application Insights**. En cas d'erreurs de prédiction signalées via l'endpoint `/feedback`, une alerte peut être déclenchée si le seuil critique (ex: 3 erreurs en 5 minutes) est atteint.
