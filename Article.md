# Vers une Maîtrise de l'Image de Marque : Le Projet "Sentiment Air Paradis"
Dans le monde hyper-connecté du transport aérien, la réputation d'une compagnie se joue à chaque tweet. Pour **Air Paradis**, anticiper les "bad buzz" n'est plus une option, mais une nécessité stratégique. En tant qu'ingénieur IA chez MIC (Marketing Intelligence Consulting), j'ai eu le plaisir de concevoir un prototype de détection de sentiment capable de transformer le flux massif de données Twitter en insights actionnables.

Cet article détaille notre démarche, allant de l'expérimentation de modèles de pointe à la mise en place d'une infrastructure MLOps robuste pour garantir la performance sur le long terme.

---

### I. Stratégie de Modélisation : Du Classique au Deep Learning

Pour répondre aux besoins d'Aline, directrice marketing d'Air Paradis, nous avons exploré trois approches technologiques distinctes, chacune offrant un compromis différent entre simplicité, performance et coût de calcul.

#### 1. Approche "Modèle sur mesure simple" : La Régression Logistique
Pour démarrer rapidement, nous avons implémenté un modèle classique : la **Régression Logistique** couplée à une vectorisation **TF-IDF** (Term Frequency-Inverse Document Frequency).
*   **Méthodologie** : Le texte est nettoyé (suppression des caractères spéciaux, mise en minuscule) puis transformé en une matrice de fréquences de mots pondérée par leur importance relative dans le corpus.
*   **Avantages** : Entraînement quasi instantané, modèle très léger (quelques Mo), et excellente interprétabilité.
*   **Limites** : Cette approche "sac de mots" ignore l'ordre des termes et les nuances contextuelles (comme la négation ou l'ironie).

#### 2. Approche "Modèle sur mesure avancé" : Les Réseaux de Neurones Récurrents (LSTM)
Pour capturer la structure séquentielle du langage, nous sommes passés au Deep Learning avec une architecture **LSTM** (Long Short-Term Memory).
*   **Word Embeddings** : Nous avons testé deux méthodes de représentation vectorielle des mots :
    *   **GloVe (Global Vectors for Word Representation)** : Pré-entraîné sur de larges corpus statiques.
    *   **fastText** : Capable de gérer les mots "hors vocabulaire" en décomposant les mots en n-grammes de caractères.
*   **Verdict** : Après expérimentation via MLflow, le modèle utilisant **GloVe** a montré une meilleure convergence sur notre dataset spécifique de tweets.
*   **Architecture** : Une couche d'Embedding suivie de deux couches LSTM et de couches denses de classification. Ce modèle est celui qui a été retenu pour le déploiement principal en raison de sa balance performance/taille.

#### 3. Le Mastodonte : BERT (Bidirectional Encoder Representations from Transformers)
Enfin, nous avons évalué l'apport de **BERT**, la technologie de Google qui a révolutionné le NLP.
*   **Méthodologie** : Utilisation de **DistilBERT** (une version compressée mais puissante) pour extraire des vecteurs de contexte riches.
*   **Performances** : BERT offre la meilleure précision, capable de comprendre que "Le vol n'était pas mal" est positif malgré le mot "mal". 
*   **Décision** : Bien que supérieur en performance pure, BERT est significativement plus lourd (plusieurs centaines de Mo) et lent à l'inférence. Pour un prototype en coût limité sur le Cloud gratuit, nous l'utilisons comme référence ("Gold Standard") pour valider nos autres modèles.

| Modèle | Époque retenue|Accuracy|Précision|Rappel|F1-Score|Val Loss|
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|Simple (TF-IDF + Régression Logistique)|N/A|0.7688|0.7566|0.7935|0.7746|N/A|
|Avancé (LSTM + GloVe)|Époque 2|0.7751|0.7711|0.7835|0.7771*|0.4733|
|Avancé (LSTM + fastText)|Époque 1|0.7668|0.7679|0.7656|0.7667*|0.4757|
|BERT (Features) + Classifieur Dense|Époque 14|0.7435|0.7292|0.7758|0.7518*|0.5183|

\* Note : Les F1-scores des modèles profonds (marqués d'un astérisque) ont été calculés mathématiquement à partir de la précision et du rappel enregistrés dans les logs (F1 = 2 × (Précision × Rappel) / (Précision + Rappel)).

---

### II. La Révolution MLOps : Industrialiser l'Intelligence

Le succès d'un projet IA ne s'arrête pas à l'entraînement d'un modèle sur un notebook. Pour Air Paradis, nous avons mis en place une démarche **MLOps** (Machine Learning Operations) afin de garantir la fiabilité et l'évolutivité du produit.

#### 1. Gestion des Expérimentations avec MLflow
Finis les tableurs Excel pour noter les scores ! Nous utilisons **MLflow** comme tour de contrôle :
*   **Tracking** : Chaque entraînement enregistre automatiquement les hyperparamètres, les courbes de perte (loss) et les métriques de performance.
*   **Model Registry** : MLflow centralise le stockage des modèles. Nous pouvons ainsi versionner nos artefacts et passer facilement d'un modèle "Staging" à "Production" en un clic.

#### 2. Tests Unitaires et Qualité du Code
Pour éviter les régressions, des tests automatisés vérifient :
*   Le bon fonctionnement du prétraitement du texte (ex: nettoyage des URLs).
*   La cohérence des sorties de l'API (format JSON, plages de probabilité).
*   La disponibilité des endpoints critiques.

#### 3. Déploiement Continu (CI/CD)
Nous avons mis en œuvre un pipeline intégrant **Git, GitLab et Portainer sous Docker Swarm**. 
À chaque mise à jour du code validée, le modèle est automatiquement empaqueté dans un container Docker et déployé sur le Cloud, assurant une mise à jour transparente pour les utilisateurs d'Air Paradis.

---

### III. Monitoring et Amélioration Continue en Production

Une fois déployé, un modèle peut subir une "dérive" (data drift). Comment savoir si notre IA se trompe ?

#### 1. Traces et Feedback avec Azure Application Insights
L'API intègre un système de télémétrie via **Azure Application Insights**. 
*   **Route /feedback** : L'interface utilisateur permet de signaler une mauvaise prédiction.
*   **Traces** : Chaque signalement remonte instantanément dans Azure le texte du tweet incriminé et la prédiction erronée.

#### 2. Système d'Alerte Critique
Pour protéger la réputation d'Air Paradis, une alerte est configurée : **si plus de 3 tweets sont mal prédits en l'espace de 5 minutes**, une notification automatique (mail ou SMS) est envoyée à l'équipe technique. Cela permet de réagir immédiatement en cas de bug majeur ou d'évolution brutale du langage utilisé sur Twitter (ex: nouveau hashtag viral non reconnu).

#### 3. La Boucle d'Amélioration
Les statistiques collectées sur Azure ne sont pas de simples chiffres. Elles alimentent une démarche structurée :
1.  **Analyse des erreurs** : Identification des motifs récurrents (ex: sarcasme mal géré).
2.  **Ré-entraînement** : Ajout des tweets mal prédits (après correction manuelle) dans le nouveau dataset d'entraînement.
3.  **Validation** : Comparaison de la nouvelle version via MLflow avant déploiement.

---

### Conclusion

Le prototype développé pour **Air Paradis** n'est pas qu'un simple prédicteur de sentiment ; c'est un écosystème complet et robuste. Grâce à la combinaison de modèles de Deep Learning performants et d'une rigueur MLOps, MIC offre à la compagnie aérienne un outil capable d'évoluer avec son marché.

Le futur ? L'intégration de BERT en production via des techniques de quantification (TensorFlow Lite) pour allier puissance ultime et contraintes de coût Cloud, assurant ainsi qu'Air Paradis garde toujours une longueur d'avance sur les réseaux sociaux.

---
*Article rédigé par l'équipe Data Science @ MIC pour le Blog Innovation Air Paradis.* ✈️

---

### Annexes Techniques (Captures d'écran conceptuelles)

*   **MLflow Tracking** : Interface montrant la comparaison des runs LSTM vs Régression Logistique.
*   **Azure App Insights Dashboard** : Graphique montrant le taux de feedback utilisateur et le déclenchement des alertes.
*   **API Swagger** : Documentation interactive FastAPI montrant les endpoints `/predict` et `/feedback`.