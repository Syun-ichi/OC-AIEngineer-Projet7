# Air Paradis - Prototype IA Sentiment Analysis + MLOps

Projet de prototype d'analyse de sentiment pour tweets avec approche MLOps complète.

## Structure du projet

```
.
├── app/                    # Application API et UI
│   ├── api/               # API FastAPI
│   └── ui/                # Interface Streamlit
├── ml/                    # Machine Learning
│   ├── data.py           # Chargement des données
│   ├── preprocess.py     # Prétraitement texte
│   ├── metrics.py        # Métriques d'évaluation
│   ├── train_simple.py   # Modèle simple (TF-IDF + Logistic Regression)
│   ├── train_advanced.py # Modèle avancé (CNN/BiLSTM)
│   └── eval_bert.py      # Évaluation BERT
├── tests/                 # Tests unitaires
├── docs/                  # Documentation
│   ├── slides/           # Présentation non-technique
│   └── blog.md           # Article de blog
├── docker-compose.yml    # MLflow avec PostgreSQL et MinIO
├── Dockerfile            # Image pour Azure Web App
└── requirements.txt      # Dépendances Python
```

## Installation

1. Créer un environnement virtuel:
```bash
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
```

2. Installer les dépendances:
```bash
pip install -r requirements.txt
```

3. Démarrer MLflow (optionnel, pour tracking):
```bash
docker-compose up -d
```

## Utilisation

### Préparation des données
```bash
python -m ml.data
```

### Entraînement des modèles
```bash
# Modèle simple
python -m ml.train_simple

# Modèle avancé
python -m ml.train_advanced

# Évaluation BERT
python -m ml.eval_bert
```

### Lancement de l'API
```bash
uvicorn app.api.main:app --reload
```

### Lancement de l'interface
```bash
streamlit run app/ui/streamlit_app.py
```

## Déploiement

Le projet utilise GitHub Actions pour le CI/CD et Azure Web App (F1) pour le déploiement.

Voir `.github/workflows/deploy.yml` pour les détails.

## Auteur

Ingénieur IA - MIC (Marketing Intelligence Consulting)

