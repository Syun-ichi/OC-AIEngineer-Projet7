# Guide de Dépannage - Déploiement Azure Web App

## Problèmes Corrigés

### ✅ Fichiers Créés/Corrigés

1. **`.deployment`** - Fichier de configuration Azure créé
2. **`.github/workflows/main_air-paradis-sentiment.yml`** - Workflow corrigé pour créer un package ZIP optimisé
3. **`.deploymentignore`** - Fichier pour exclure les fichiers volumineux

## Vérifications à Faire dans Azure Portal

### 1. Configuration de l'Application (Configuration > Application settings)

Assurez-vous que ces variables d'environnement sont définies :

```
MODEL_TYPE=advanced
PYTHONUNBUFFERED=1
PORT=8000
```

Si vous utilisez Application Insights, ajoutez aussi :
```
APPLICATIONINSIGHTS_CONNECTION_STRING=<votre_connection_string>
```

### 2. Startup Command (Configuration > General settings)

Dans la section **Startup Command**, définissez :

```bash
bash startup.sh
```

Ou directement :

```bash
uvicorn app.api.main:app --host 0.0.0.0 --port $PORT --workers 1
```

**Note importante** : Sur le plan F1 (gratuit), utilisez `--workers 1` au lieu de `--workers 2` car le plan F1 n'a qu'un seul processeur.

### 3. Stack Runtime

Vérifiez que le **Runtime stack** est défini sur **Python 3.11**

### 4. Type de Déploiement

Assurez-vous que le **Deployment Center** indique **Code** (pas Container)

## Vérifications GitHub Actions

### Secrets Requis

Vérifiez que ces secrets sont bien configurés dans GitHub (Settings > Secrets and variables > Actions) :

- ✅ `AZUREAPPSERVICE_CLIENTID_6FF0F8CDDD2B422983297E99E4F04A1B`
- ✅ `AZUREAPPSERVICE_TENANTID_E66696BCFDBD4BBC86D5B70C08C79247`
- ✅ `AZUREAPPSERVICE_SUBSCRIPTIONID_1DADCE4D0724407BBD9BA7F9BC60BC3A`

### Logs du Workflow

1. Allez dans **Actions** sur GitHub
2. Cliquez sur le dernier workflow exécuté
3. Vérifiez les logs de chaque étape, notamment :
   - "Create deployment package" - Vérifiez que le ZIP est créé
   - "Deploy web App" - Vérifiez qu'il n'y a pas d'erreur

## Erreur 400 (Bad Request) lors du Déploiement

Si vous obtenez une erreur **"Bad Request (CODE: 400)"** lors du déploiement, voici les causes possibles :

### 1. Package ZIP trop volumineux

**Symptôme** : Erreur 400 lors du déploiement avec OneDeploy

**Solution** :
- Vérifiez la taille du package dans les logs GitHub Actions
- La limite pour le plan F1 est d'environ 100MB
- Si les modèles sont trop volumineux :
  - Utilisez Azure Blob Storage pour stocker les modèles
  - Téléchargez les modèles depuis MLflow au démarrage
  - Excluez les modèles du package et téléchargez-les après le déploiement

### 2. Format du ZIP incorrect

**Solution** :
- Le ZIP doit contenir les fichiers à la racine (pas dans un sous-dossier)
- Vérifiez que `startup.sh`, `requirements.txt`, et `.deployment` sont à la racine du ZIP
- Utilisez `unzip -l deploy.zip` pour vérifier la structure

### 3. Quotas de stockage insuffisants

**Solution** :
- Vérifiez les quotas dans Azure Portal > App Service > Configuration > General settings
- Le plan F1 a des limites de stockage (1GB)
- Passez à un plan supérieur si nécessaire

### 4. Configuration Azure incorrecte

**Vérifications dans Azure Portal** :

1. **Runtime Stack** :
   - Allez dans **Configuration > General settings**
   - Vérifiez que **Stack** = **Python**
   - Vérifiez que **Major version** = **3.11** ou **3.12**
   - Si ce n'est pas le cas, modifiez et **sauvegardez**

2. **Startup Command** :
   - Dans **Configuration > General settings**
   - Vérifiez que **Startup Command** est défini : `bash startup.sh`
   - Ou directement : `uvicorn app.api.main:app --host 0.0.0.0 --port $PORT --workers 1`
   - **Important** : Sauvegardez après modification

3. **Type de déploiement** :
   - Allez dans **Deployment Center**
   - Vérifiez que le type est **Code** (pas Container)

4. **Variables d'environnement** :
   - Dans **Configuration > Application settings**
   - Vérifiez que ces variables existent :
     - `MODEL_TYPE=advanced`
     - `PYTHONUNBUFFERED=1`
   - **Important** : Sauvegardez après modification

5. **Vérifier via Azure CLI** (depuis votre machine locale) :
   ```bash
   az webapp config show --name air-paradis-sentiment --resource-group <votre-rg> --query linuxFxVersion
   ```
   Doit retourner quelque chose comme `PYTHON|3.11` ou `PYTHON|3.12`

## Problèmes Courants

### Erreur : "Module not found"

**Cause** : Les dépendances ne sont pas installées correctement.

**Solution** :
1. Vérifiez que `requirements.txt` contient toutes les dépendances
2. Dans Azure Portal > Configuration > General settings, vérifiez que **SCM_DO_BUILD_DURING_DEPLOYMENT** est activé

### Erreur : "Port already in use" ou "Cannot bind to port"

**Cause** : Le port n'est pas correctement configuré.

**Solution** :
1. Vérifiez que la variable d'environnement `PORT` est définie (Azure la définit automatiquement)
2. Vérifiez que `startup.sh` utilise `$PORT` et non un port fixe

### Erreur : "Model not found"

**Cause** : Les modèles ne sont pas inclus dans le package de déploiement.

**Solution** :
1. Vérifiez que les modèles sont dans `app/api/model/` ou `models/`
2. Vérifiez les logs du workflow pour confirmer que ces répertoires sont copiés

### Erreur : "Startup script not found"

**Cause** : Le fichier `startup.sh` n'est pas dans le package ou n'est pas exécutable.

**Solution** :
1. Vérifiez que `startup.sh` est à la racine du projet
2. Le workflow le rend automatiquement exécutable, mais vous pouvez aussi le faire manuellement :
   ```bash
   chmod +x startup.sh
   ```

### Déploiement réussi mais l'application ne démarre pas

**Solution** :
1. Allez dans Azure Portal > App Service > Log stream
2. Vérifiez les logs en temps réel pour voir l'erreur exacte
3. Allez dans Azure Portal > App Service > Logs > Application Logging
4. Activez **Application Logging (Filesystem)** et **Detailed Error Messages**

## Test du Déploiement

Après le déploiement, testez l'API :

```bash
# Test de santé
curl https://air-paradis-sentiment.azurewebsites.net/health

# Test de l'endpoint principal
curl https://air-paradis-sentiment.azurewebsites.net/

# Test de prédiction
curl -X POST https://air-paradis-sentiment.azurewebsites.net/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "J'adore ce vol!"}'
```

## Amélioration du Script startup.sh

Si vous avez des problèmes avec le script actuel, vous pouvez le modifier pour ajouter plus de logging :

```bash
#!/bin/bash

# Script de démarrage pour Azure Web App
PORT=${PORT:-8000}

echo "Starting application on port $PORT"
echo "Python version: $(python --version)"
echo "Working directory: $(pwd)"
echo "Files in current directory:"
ls -la

# Vérifier que les modèles existent
if [ -d "app/api/model" ]; then
    echo "Model directory found"
    ls -la app/api/model/
else
    echo "WARNING: Model directory not found"
fi

# Démarrer l'API
exec uvicorn app.api.main:app \
    --host 0.0.0.0 \
    --port $PORT \
    --workers 1 \
    --log-level info
```

## Contact Support

Si le problème persiste :
1. Vérifiez les logs Azure (Log stream)
2. Vérifiez les logs GitHub Actions
3. Vérifiez la taille du package (ne doit pas dépasser ~100MB pour le plan F1)

