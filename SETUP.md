# Guide d'Installation et Configuration

## Prérequis

- Python 3.11+
- Docker et Docker Compose (pour MLflow)
- Git
- Compte Azure (pour le déploiement)

## Installation

### 1. Environnement Virtuel

```bash
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
```

### 2. Installation des Dépendances

```bash
pip install -r requirements.txt
```

### 3. Téléchargement des Embeddings

#### GloVe (Recommandé)

```bash
python scripts/download_embeddings.py
```

Ou manuellement :
1. Télécharger depuis https://nlp.stanford.edu/projects/glove/
2. Extraire `glove.6B.100d.txt` dans `embeddings/glove/`

#### fastText (Optionnel)

Le script tentera de télécharger via gensim, sinon :
1. Télécharger depuis https://fasttext.cc/docs/en/pretrained-vectors.html
2. Placer dans `embeddings/fasttext/`

### 4. Configuration MLflow

Créer un fichier `.env` à partir de `.env.example` :

```bash
cp .env.example .env
```

Éditer `.env` avec vos configurations.

### 5. Démarrer MLflow (Optionnel)

```bash
docker-compose up -d
```

MLflow sera accessible sur http://localhost:5000

## Préparation des Données

### Charger et Préparer les Données

```bash
python scripts/prepare_data.py
```

Les données seront divisées en train/val/test et sauvegardées dans `data/processed/`.

## Entraînement des Modèles

### Modèle Simple

```bash
python -m ml.train_simple
```

### Modèle Avancé avec GloVe

```bash
python -m ml.train_advanced --embedding glove
```

### Modèle Avancé avec fastText

```bash
python -m ml.train_advanced --embedding fasttext
```

### Évaluation BERT (Optionnel)

```bash
python -m ml.eval_bert
```

## Sélection du Meilleur Modèle

Après avoir entraîné tous les modèles :

```bash
python scripts/select_best_model.py
```

Le meilleur modèle sera automatiquement promu en "Production" dans MLflow Registry.

## Tests

```bash
pytest tests/ -v
```

## Lancement Local

### API

```bash
uvicorn app.api.main:app --reload
```

L'API sera accessible sur http://localhost:8000

### Interface Streamlit

```bash
streamlit run app/ui/streamlit_app.py
```

L'interface sera accessible sur http://localhost:8501

## Déploiement Azure

### 1. Créer une Azure Web App

1. Aller sur le portail Azure
2. Créer une nouvelle Web App
3. Choisir le plan F1 (gratuit)
4. Noter le nom de l'app

### 2. Créer Azure Container Registry (ACR)

1. Créer une ACR dans Azure
2. Noter le nom du registre

### 3. Configurer les Secrets GitHub

Dans GitHub > Settings > Secrets, ajouter :

- `AZURE_CREDENTIALS` : Service Principal credentials (JSON)
- `AZURE_CONTAINER_REGISTRY` : URL de l'ACR
- `AZURE_CLIENT_ID` : Client ID du Service Principal
- `AZURE_CLIENT_SECRET` : Secret du Service Principal

### 4. Configuration Application Insights

1. Créer une ressource Application Insights dans Azure
2. Noter la Connection String
3. Dans Azure Web App > Configuration, ajouter :
   - `APPLICATIONINSIGHTS_CONNECTION_STRING` : Votre connection string

### 5. Push vers GitHub

```bash
git add .
git commit -m "Initial commit"
git push origin main
```

Le pipeline GitHub Actions se déclenchera automatiquement.

## Conversion TensorFlow Lite (Si nécessaire)

Si le modèle est trop lourd pour Azure F1 :

```bash
python scripts/convert_to_tflite.py --model models/advanced_model.h5 --output models/advanced_model.tflite
```

Puis adapter `app/api/models.py` pour charger le modèle TFLite.

## Troubleshooting

### Erreur : Module non trouvé

Vérifier que vous êtes dans l'environnement virtuel et que toutes les dépendances sont installées.

### Erreur : Modèle non chargé

Vérifier que les modèles sont bien dans `models/` ou que MLflow est correctement configuré.

### Erreur : MLflow non accessible

Vérifier que Docker Compose est lancé : `docker-compose ps`

### Erreur : Embeddings non trouvés

Vérifier que les fichiers sont bien dans `embeddings/glove/` ou `embeddings/fasttext/`.

## Support

Pour toute question, contacter l'équipe IA de MIC.

