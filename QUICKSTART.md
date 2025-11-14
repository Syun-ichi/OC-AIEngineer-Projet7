# Guide de Démarrage Rapide

## Installation Rapide

```bash
# 1. Créer environnement virtuel
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. Installer dépendances
pip install -r requirements.txt

# 3. Télécharger embeddings GloVe (optionnel mais recommandé)
python scripts/download_embeddings.py

# 4. Préparer les données
python scripts/prepare_data.py
```

## Entraînement Rapide (Modèle Simple)

```bash
# Entraîner le modèle simple (rapide, ~5-10 min)
python -m ml.train_simple
```

Le modèle sera sauvegardé dans `models/simple_model.pkl`

## Test Local Rapide

### Option 1 : Utiliser le modèle simple (recommandé pour test rapide)

```bash
# Dans un terminal : API
uvicorn app.api.main:app --reload --env-file config_example.txt

# Dans un autre terminal : Interface
streamlit run app/ui/streamlit_app.py
```

### Option 2 : Modèle avancé (nécessite embeddings)

```bash
# 1. Entraîner le modèle avancé (plus long, ~30-60 min)
python -m ml.train_advanced --embedding glove

# 2. Lancer API avec modèle avancé
MODEL_TYPE=advanced uvicorn app.api.main:app --reload

# 3. Lancer interface
streamlit run app/ui/streamlit_app.py
```

## Tests

```bash
pytest tests/ -v
```

## Structure des Fichiers Importants

- `ml/train_simple.py` : Entraînement modèle classique
- `ml/train_advanced.py` : Entraînement modèle avancé
- `app/api/main.py` : API FastAPI
- `app/ui/streamlit_app.py` : Interface utilisateur
- `scripts/prepare_data.py` : Préparation des données
- `tests/` : Tests unitaires

## Dépannage Rapide

**Erreur : Module non trouvé**
```bash
pip install -r requirements.txt
```

**Erreur : Données non trouvées**
```bash
python scripts/prepare_data.py
```

**Erreur : Modèle non chargé**
Vérifier que le modèle existe dans `models/` ou que MLflow est configuré.

**Modèle simple pour test rapide**
Utiliser `MODEL_TYPE=simple` pour utiliser le modèle classique (plus léger).

