<!-- 5d7ea114-2e24-4d9a-b4f9-9d1ed525555e afe3e8a9-fca5-4d4b-addb-60b5b119927f -->
# Plan de réalisation – Prototype IA Sentiment + MLOps (Air Paradis)

## Périmètre et livrables

- **Produit démo**: API FastAPI de prédiction + interface Streamlit (local et démo) consommant l’API.
- **Expérimentation**: 2 approches de modélisation (classique et avancée) + essai BERT.
- **MLOps**: MLflow (tracking, registry, serving test), CI/CD GitHub Actions vers Azure Web App (F1), tests unitaires, monitoring App Insights.
- **Docs**: Présentation non-tech (slides) et article de blog récap.

## Données

- Source: dataset open-source Twitter sentiment (`training.1600000.processed.noemoticon.csv`) présent dans le workspace.
- Split: train/val/test stratifé; prétraitements: nettoyage texte, tokenization, normalisation emojis/URLs/mentions.

## Expérimentations Modèle

- **Approche A – Modèle sur mesure simple**: pipeline TF-IDF + Régression Logistique; métriques: accuracy, F1, ROC-AUC; optim. via grid search; logs MLflow.
- **Approche B – Modèle sur mesure avancé (à déployer)**:
- Réseau Keras (1D CNN ou BiLSTM) avec embeddings pré-entraînés; comparer **GloVe** vs **fastText**; choisir le meilleur selon F1.
- Callbacks: early stopping, reduce LR; régularisation (dropout); logs + artefacts (confusion matrix) dans MLflow.
- **Essai C – BERT**: évaluer `bert-base-uncased` ou `distilbert-base-uncased` (transformers); comparer aux meilleurs de B; si gains significatifs mais trop lourd, documenter et ne pas déployer.

## Tracking & Registry (MLflow)

- Démarrer un serveur MLflow local pour dev; consigner runs, params, métriques, artefacts; enregistrer modèles dans **Model Registry**; taguer le meilleur comme `Production`.
- Tester MLflow Serving local (optionnel) pour démonstration.

## API de prédiction (FastAPI)

- Endpoint `POST /predict` recevant un tweet, renvoyant label + proba + version du modèle.
- Chargement du modèle depuis artefact MLflow (ou snapshot packagé). Gestion d’erreurs/temps d’attente.

## Interface (Streamlit)

- Champ texte, bouton "Analyser", affichage du sentiment, proba, version modèle; bouton "Mauvaise prédiction" pour feedback.

## Déploiement Cloud (Azure Web App – F1)

- Conteneur ou App Python: Dockerfile léger (slim), healthcheck, variables d’env; artefacts modèle copiés ou fetch depuis MLflow à startup (cache).
- Budget F1: si modèle avancé trop lourd, fallback: logistic regression ou **TFLite** (conversion post-training) pour Keras.

## CI/CD (GitHub Actions)

- Workflow: lint + tests + build image + push registry + deploy to Azure Web App (via Publish Profile/Service Principal secrets).
- Step pour exécuter tests unitaires et un smoke test d’API.

## Tests & Qualité

- Unitaires: préprocessing, prédicteur, endpoint FastAPI (TestClient), fonctions App Insights.
- Contrôles: seuil proba calibré sur val; guardrails entrée (longueur max, langue).

## Monitoring (Azure Application Insights)

- Télémetrie: traces pour prédictions et "mauvaises prédictions" remontées depuis Streamlit (tweet + prédiction, hashé/anonymisé si besoin).
- Alerte: règle de seuil (ex: ≥3 mauvaises prédictions en 5 minutes) → email/SMS.
- Esquisse de boucle d’amélioration: échantillonnage des erreurs, revue régulière, ré-entraînement programmé.

## Structure du repo (proposée)

- `app/api/main.py` (FastAPI) — `app/api/models.py`, `app/api/schemas.py`, `app/api/deps.py`
- `app/ui/streamlit_app.py`
- `ml/experiments/` (notebooks/scripts) — `ml/train_simple.py`, `ml/train_advanced.py`, `ml/eval_bert.py`
- `ml/preprocess.py`, `ml/data.py`, `ml/metrics.py`
- `mlflow/` (configs) + `mlruns/` (local) ou remote URI
- `tests/` (unitaires)
- `Dockerfile`, `docker-compose.yml`, `requirements.txt`
- `.github/workflows/deploy.yml`
- `docs/slides/` et `docs/blog.md`

## Points clés de sécurité/coût

- Secrets GitHub (Azure creds); contrôle taille image; CPU-only; logs prudents sur données sensibles.

## Plan de repli

- Si mémoire/temps déploiement insuffisant: utiliser modèle classique; sinon TFLite pour Keras.

### To-dos

- [ ] Préparer et charger le dataset, split train/val/test, nettoyages texte
- [ ] Configurer MLflow serveur local et conventions de tracking/registry
- [ ] Entraîner pipeline TF-IDF + Régression Logistique avec GridSearchCV
- [ ] Télécharger et intégrer GloVe et fastText pour Keras
- [ ] Entraîner CNN/BiLSTM Keras avec deux embeddings et comparer F1
- [ ] Évaluer DistilBERT/BERT pour référence de performance
- [ ] Sélectionner le meilleur modèle et l’enregistrer dans MLflow Registry
- [ ] Créer API FastAPI /predict chargeant le modèle depuis artefact
- [ ] Créer interface Streamlit consommant l’API et bouton feedback
- [ ] Conteneuriser et déployer sur Azure Web App (F1) avec secrets
- [ ] Mettre en place CI/CD GitHub Actions (lint, tests, build, deploy)
- [ ] Écrire tests unitaires (préproc, prédiction, endpoints, utils)
- [ ] Intégrer Azure Application Insights et règle d’alerte
- [ ] Option TFLite pour modèle Keras si taille trop grande
- [ ] Rédiger slides non techniques et article de blog