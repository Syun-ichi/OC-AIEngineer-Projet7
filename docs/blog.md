# Analyse de Sentiment sur les Réseaux Sociaux : un Prototype MLOps pour Air Paradis

## Introduction

Dans un contexte où les réseaux sociaux jouent un rôle crucial dans la perception des marques, anticiper les bad buzz est devenu un enjeu majeur pour les entreprises. C'est dans cette optique que nous avons développé un prototype d'analyse de sentiment pour Air Paradis, permettant de prédire automatiquement le sentiment associé aux tweets.

Cet article présente notre démarche, depuis la modélisation jusqu'au déploiement en production avec une approche MLOps complète.

## Le Défi

Le challenge était double :
1. **Modélisation** : Créer des modèles performants pour la classification de sentiment
2. **MLOps** : Mettre en place un pipeline robuste de déploiement et de monitoring

## Approches de Modélisation Testées

### 1. Modèle Classique : TF-IDF + Régression Logistique

Notre première approche utilise des techniques classiques de traitement du langage naturel :
- **TF-IDF** (Term Frequency-Inverse Document Frequency) pour vectoriser les textes
- **Régression Logistique** pour la classification binaire

**Avantages** :
- Rapide à entraîner et à prédire
- Facile à interpréter
- Peu gourmand en ressources

**Résultats** : Cette approche atteint de bonnes performances (~85% F1-score) et constitue une excellente baseline.

### 2. Modèle Avancé : Réseaux de Neurones avec Embeddings Pré-entraînés

Pour améliorer les performances, nous avons testé deux architectures de réseaux de neurones :

#### Architecture CNN + BiLSTM
- **Embeddings pré-entraînés** : Comparaison entre GloVe et fastText
- **Couches CNN 1D** : Pour capturer les motifs locaux dans les textes
- **BiLSTM** : Pour prendre en compte le contexte bidirectionnel
- **Régularisation** : Dropout et early stopping pour éviter le surapprentissage

**Résultats** : Le modèle avec GloVe atteint ~88% F1-score, légèrement supérieur à fastText dans notre cas.

### 3. Évaluation BERT

Nous avons également évalué **DistilBERT**, une version plus légère de BERT, pour référence :
- **Performances** : ~90% F1-score
- **Inconvénient** : Modèle plus volumineux et plus lent à l'inférence

## Choix du Modèle pour la Production

Après comparaison, nous avons sélectionné le **modèle avancé avec GloVe** comme modèle de production car :
- Bon compromis performance/taille
- Temps de réponse acceptable (< 100ms)
- Compatible avec les limitations Azure Web App (F1 gratuit)

## Approche MLOps : MLflow pour le Tracking

### Expérimentation et Versioning

MLflow nous permet de :
- **Tracker** tous nos essais : hyperparamètres, métriques, artefacts
- **Comparer** facilement les modèles
- **Versionner** les modèles via le Model Registry
- **Reproduire** les expériences

Chaque modèle entraîné est automatiquement enregistré avec :
- Ses hyperparamètres
- Ses métriques (accuracy, precision, recall, F1, ROC-AUC)
- Ses artefacts (matrice de confusion, graphiques)

### Gestion du Cycle de Vie

Le Model Registry de MLflow permet de gérer les versions et les stages (Staging, Production, Archived), facilitant les déploiements et les rollbacks.

## Déploiement en Production

### Architecture

Notre architecture de production comprend :

1. **API FastAPI** : Endpoint REST pour les prédictions
   - Endpoint `/predict` : Prédiction de sentiment
   - Endpoint `/feedback` : Collecte des retours utilisateurs
   - Healthcheck automatique

2. **Interface Streamlit** : Interface utilisateur simple et intuitive
   - Saisie de tweet
   - Affichage du sentiment et de la probabilité
   - Bouton de feedback pour signaler les erreurs

3. **Déploiement Azure Web App** : Hébergement sur plan gratuit (F1)
   - Conteneur Docker optimisé
   - Auto-scaling basique
   - HTTPS automatique

### CI/CD avec GitHub Actions

Notre pipeline automatisé inclut :
- **Lint** : Vérification du code (flake8, black)
- **Tests** : Tests unitaires et coverage
- **Build** : Construction de l'image Docker
- **Deploy** : Déploiement automatique sur Azure
- **Smoke test** : Vérification post-déploiement

Cette automatisation garantit :
- Qualité du code
- Sécurité des déploiements
- Rapidité de mise en production

## Monitoring avec Azure Application Insights

### Collecte de Données

Toutes les prédictions sont tracées dans Application Insights :
- Timestamp
- Texte du tweet (anonymisé si nécessaire)
- Prédiction et probabilité
- Performance (temps de réponse)

### Gestion des Erreurs

Les feedbacks utilisateurs signalant des erreurs sont également collectés :
- Texte du tweet
- Prédiction incorrecte
- Timestamp

### Alertes Automatiques

Une alerte est configurée pour détecter :
- **Condition** : ≥3 prédictions incorrectes en 5 minutes
- **Action** : Envoi d'email/SMS pour notification immédiate

Cette alerte permet de réagir rapidement en cas de dégradation du modèle.

## Stratégie d'Amélioration Continue

### Collecte et Analyse

1. **Collecte hebdomadaire** des erreurs signalées
2. **Analyse** des patterns récurrents
3. **Identification** des cas limites (sarcasme, ironie, nouveaux termes)

### Ré-entraînement

Le modèle peut être ré-entraîné :
- **Automatiquement** : Quand le nombre d'erreurs dépasse un seuil
- **Programmé** : Tous les mois pour intégrer de nouvelles données
- **Manuel** : Sur demande après analyse approfondie

### Déploiement Progressif

Lors d'un nouveau modèle :
1. Validation sur test set
2. Déploiement progressif (canary deployment)
3. Monitoring intensif les premiers jours
4. Rollback automatique si dégradation

## Résultats et Bénéfices

### Pour Air Paradis

- **Réactivité** : Détection rapide des sentiments négatifs
- **Proactivité** : Anticipation des bad buzz
- **Amélioration continue** : Modèle qui s'adapte aux nouvelles tendances

### Pour l'Équipe Technique

- **Traçabilité** : Tous les modèles sont versionnés et comparables
- **Automatisation** : Pipeline CI/CD réduisant les erreurs
- **Monitoring** : Visibilité en temps réel sur la performance

## Leçons Apprises

1. **Simplicité d'abord** : Le modèle classique peut être suffisant selon les besoins
2. **MLOps dès le début** : Intégrer MLflow dès le départ facilite l'expérimentation
3. **Monitoring essentiel** : Sans monitoring, impossible d'améliorer
4. **Feedback utilisateur** : Inestimable pour détecter les cas limites

## Conclusion

Ce projet illustre l'importance d'une approche MLOps complète pour les projets de machine learning en production. En combinant modélisation soignée, tracking des expériences, déploiement automatisé et monitoring continu, nous avons créé un système robuste et évolutif.

Les principes appliqués ici sont généralisables à d'autres cas d'usage : analyse de sentiment pour d'autres marques, classification de documents, détection de spam, etc.

**Next steps** :
- Expansion à d'autres réseaux sociaux (Facebook, Instagram)
- Analyse multi-labels (émotions plus fines)
- Modèles de détection d'anomalies pour les tweets suspects

---

*Article rédigé par l'équipe IA de MIC (Marketing Intelligence Consulting)*

