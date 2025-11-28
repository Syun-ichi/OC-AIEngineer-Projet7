# Déploiement Azure Web App - Type "Code"

Ce projet est maintenant configuré pour déployer sur Azure Web App en mode **"Code"** (sans Container Registry), ce qui évite les coûts d'ACR.

## Fichiers de Configuration Créés

### 1. `startup.sh`
Script de démarrage utilisé par Azure Web App pour lancer l'API FastAPI avec uvicorn.

### 2. `.deployment`
Fichier de configuration Azure qui indique d'utiliser `startup.sh` pour démarrer l'application.

### 3. `.github/workflows/deploy.yml` (modifié)
Workflow GitHub Actions mis à jour pour :
- Créer un package ZIP avec le code source
- Déployer directement sur Azure Web App (sans Docker/ACR)
- Supprimer les étapes de build Docker et push vers ACR

## Configuration Azure Web App

Lors de la création de votre Azure Web App, choisissez :

1. **Type de déploiement** : Code (pas Container)
2. **Stack** : Python 3.11
3. **Plan** : F1 (gratuit) ou autre selon vos besoins

### Paramètres de l'Application (Configuration > Application settings)

Ajoutez ces variables d'environnement :

```
MODEL_TYPE=advanced
PYTHONUNBUFFERED=1
APPLICATIONINSIGHTS_CONNECTION_STRING=<votre_connection_string>
```

### Startup Command (Configuration > General settings)

Azure devrait détecter automatiquement `startup.sh`, mais vous pouvez aussi définir manuellement :

```
bash startup.sh
```

Ou directement :

```
uvicorn app.api.main:app --host 0.0.0.0 --port $PORT --workers 2
```

## Secrets GitHub Actions Requis

Vous n'avez plus besoin de :
- ❌ `AZURE_CONTAINER_REGISTRY`
- ❌ `AZURE_CLIENT_ID`
- ❌ `AZURE_CLIENT_SECRET`

Vous avez toujours besoin de :
- ✅ `AZURE_CREDENTIALS` (pour l'authentification Azure)

## Fichiers Inclus dans le Déploiement

Le package ZIP créé par le workflow inclut :
- ✅ `app/` (toute l'API)
- ✅ `ml/preprocess.py` et `ml/__init__.py` (nécessaires pour l'API)
- ✅ `models/` (modèles entraînés)
- ✅ `app/api/model/` (modèles avancés)
- ✅ `requirements.txt`
- ✅ `startup.sh`
- ✅ `.deployment`

Exclut :
- ❌ Fichiers de tests, docs, scripts d'entraînement
- ❌ Dockerfiles (non nécessaires en mode code)
- ❌ Données d'entraînement (CSV)
- ❌ Embeddings (trop volumineux, à télécharger si nécessaire)

## Notes Importantes

1. **Modèles** : Assurez-vous que vos modèles entraînés sont dans `models/` ou `app/api/model/` avant le déploiement.

2. **Taille du package** : Azure Web App a une limite de taille pour les déploiements. Si votre package est trop volumineux, vous devrez peut-être :
   - Utiliser Azure Blob Storage pour les modèles volumineux
   - Utiliser MLflow pour charger les modèles à distance

3. **Dépendances système** : Si votre application nécessite des dépendances système (comme gcc, g++ pour certaines bibliothèques Python), vous devrez peut-être utiliser un script de démarrage personnalisé ou passer à un plan App Service qui supporte les buildpacks personnalisés.

4. **Port** : Azure Web App expose automatiquement le port via la variable d'environnement `PORT`. Le script `startup.sh` utilise cette variable.

## Test du Déploiement

Après le déploiement, testez l'API :

```bash
curl https://air-paradis-sentiment.azurewebsites.net/health
```

## Avantages du Mode "Code"

- ✅ Pas de coût pour Container Registry
- ✅ Déploiement plus rapide (pas de build Docker)
- ✅ Plus simple à déboguer (logs directs)
- ✅ Utilise les buildpacks Azure (gestion automatique des dépendances)

## Inconvénients

- ⚠️ Moins de contrôle sur l'environnement (vs Docker)
- ⚠️ Limites de taille pour le package de déploiement
- ⚠️ Dépendances système peuvent nécessiter une configuration supplémentaire

