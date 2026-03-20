# ✈️ Air Paradis - Détection de Sentiment & MLOps

Bienvenue dans le dépôt du projet **Sentiment Air Paradis**. 
Ce projet est un prototype d'intelligence artificielle conçu pour la compagnie aérienne Air Paradis. Son objectif est d'analyser en temps réel le sentiment des tweets (positif ou négatif) afin d'anticiper les "bad buzz" et de mieux gérer la réputation en ligne de la marque.

Au-delà de la simple modélisation, ce projet intègre une approche **MLOps** complète pour assurer le suivi, le déploiement et l'amélioration continue du modèle en production.

---

## 🚀 Fonctionnalités Principales

*   **API de Prédiction (FastAPI)** : Un endpoint performant pour analyser le sentiment d'un texte donné.
*   **Boucle de Feedback** : Un système permettant aux utilisateurs de signaler les mauvaises prédictions afin de ré-entraîner les modèles ultérieurement.
*   **Tracking des Expérimentations (MLflow)** : Suivi automatisé des hyperparamètres, des métriques et gestion du registre des modèles.
*   **Déploiement Conteneurisé (Docker)** : Infrastructure reproductible utilisant Docker et Docker Compose / Swarm.
*   **Modèles d'IA Multiples** : De la Régression Logistique classique aux réseaux de neurones profonds (LSTM) et architectures Transformers (BERT).

---

## 🛠️ Stack Technique

*   **Langage** : Python 3.12
*   **Machine Learning / Deep Learning** : TensorFlow, Keras, Scikit-Learn, Transformers (Hugging Face)
*   **NLP** : NLTK, Gensim, GloVe, fastText
*   **Backend / API** : FastAPI, Uvicorn, Pydantic
*   **MLOps & Tracking** : MLflow
*   **Tests** : Pytest
*   **Déploiement** : Docker, Docker Compose

---

## 📁 Structure du Projet

```text
.
├── app/                    # Code de l'application (API & Frontend)
│   ├── api/                # Backend FastAPI (main.py, endpoints, modèles Pydantic)
│   └── frontend/           # Interface utilisateur
├── data/                   # Données brutes et prétraitées
├── embeddings/             # Fichiers d'embeddings (GloVe, fastText)
├── models/                 # Modèles entraînés et sauvegardés
├── .env                    # Variables d'environnement
├── .gitlab-ci.yml          # Configuration pour le pipeline CI/CD
├── mlflow.db               # Base de données SQLite pour le tracking MLflow
├── mlflow_config.py        # Configuration de l'environnement MLflow
├── docker-compose.yml      # Configuration pour lancer les services en local (conf. développement)
├── swarm-compose.yaml      # Configuration pour le déploiement Docker Swarm
├── requirements.txt        # Dépendances Python du projet
├── Nb.ipynb                # Notebook Jupyter de recherche et d'entraînement
├── textprocessor.py        # Fichier de prétraitement du texte
├── Article.md              # Article de publication
└── README.md               # Documentation du projet (ce fichier)
```



---

## 🧠 Approche Modélisation

Trois approches ont été explorées lors de la phase de R&D :
1.  **Modèle Simple (Baseline)** : TF-IDF + Régression Logistique. Léger et rapide.
2.  **Modèle Avancé (Deep Learning)** : Réseaux récurrents (LSTM) couplés à des embeddings pré-entraînés (GloVe / fastText). C'est le modèle équilibré retenu pour la production.
3.  **Modèle État de l'Art** : Extraction de features avec DistilBERT + Classifieur Dense. Utilisé comme *Gold Standard*.

---

## ⚙️ Installation et Lancement (Local)

### 1. Prérequis
*   Python 3.12+
*   Docker & Docker Compose (Optionnel, mais recommandé pour l'API et MLflow)
*   Environnement virtuel (`venv` ou autre)

### 2. Installation des dépendances

```shell script
# Création et activation de l'environnement virtuel
python -m venv .venv
source .venv/bin/activate  # Sur Windows: .venv\Scripts\activate

# Installation des paquets
pip install -r requirements.txt
```


### 3. Lancer le Tracking MLflow

Pour visualiser les expériences d'entraînement :
```shell script
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

*Accédez à l'interface MLflow via `http://localhost:5000`*

### 4. Lancer l'API (FastAPI)

```shell script
cd app/api
uvicorn main:app --reload
```

*La documentation interactive (Swagger) sera disponible sur `http://localhost:8000/docs`*

### 5. Lancement via Docker Compose

Pour lancer l'ensemble de la stack (API + MLflow + base de données potentielle) en une seule commande :
```shell script
docker-compose up -d
```


---

## 🧪 Tests

Pour exécuter les tests unitaires et s'assurer de la fiabilité de l'API et du prétraitement :
```shell script
cd app/api
pytest pytest.ini
```


---
*Projet développé par l'équipe Data Science (MIC) pour Air Paradis.*
