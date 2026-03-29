# ✈️ Air Paradis : Analyse de sentiments et industrialisation MLOps

## Introduction

Dans l'aérien, l'image de marque est volatile. Un tweet d'insatisfaction peut nuire à une compagnie en quelques minutes. Le projet **Air Paradis** dépasse le simple prototype pour proposer une solution industrielle capable d'identifier automatiquement ces sentiments.

C'est ici qu'intervient le **MLOps** : unifier l'expérimentation, le déploiement et la supervision. Un modèle performant ne suffit pas ; il doit être versionné, testé et capable d'évoluer avec les données réelles pour constituer un véritable outil d'aide à la décision.

---

## 1. Trois approches pour un même objectif

Trois familles de modèles ont été explorées pour traiter les tweets, chacune offrant un compromis différent entre complexité et précision.

### 1.1 TF-IDF + Régression Logistique : La base robuste
Cette approche classique transforme les tweets nettoyés en vecteurs numériques basés sur l'importance des mots. 

* **Avantages :** Rapide, peu coûteuse en ressources et facile à interpréter. C’est une base de référence idéale.
* **Limites :** En traitant le texte comme une simple collection de mots, elle ignore la structure des phrases et peine face à l'ironie ou aux nuances contextuelles.

### 1.2 LSTM et Embeddings : La lecture séquentielle
Le réseau de neurones récurrent **LSTM** (*Long Short-Term Memory*) prend en compte l'ordre des mots. Pour enrichir la compréhension, deux types d'**embeddings** ont été testés : **GloVe** (statistiques globales) et **fastText** (robuste aux fautes de frappe).

* **Avantages :** Meilleure saisie des séquences et du style informel des tweets.
* **Limites :** Pipeline plus complexe, entraînement plus long et sensibilité accrue aux hyperparamètres.

### 1.3 BERT : L'ambition contextuelle
S'appuyant sur une version légère de **BERT** (DistilBERT), cette approche interprète les mots **dans leur contexte** global plutôt qu'individuellement.

* **Avantages :** Excellente gestion des ambiguïtés et de l'ironie. C'est le plafond de performance actuel en NLP.
* **Limites :** Modèle lourd, lent à l'inférence et coûteux à déployer, exigeant une infrastructure plus solide.

### 1.4 Ce que montrent les résultats

> Il n’existe pas de “meilleur modèle” dans l’absolu, seulement des compromis différents selon l’objectif poursuivi.

| Approche | Force principale | Limite principale | Usage pertinent |
|---|---|---|---|
| TF-IDF + régression logistique | Simplicité et rapidité | Peu de contexte | Prototype rapide, baseline |
| LSTM + embeddings | Meilleure compréhension séquentielle | Complexité accrue | Compromis performance/coût |
| BERT | Contextualisation avancée | Lourd et plus coûteux | Référence haute performance |

### Figure 1 — Comparaison des modèles

| Métriques | Modèle simple | GloVe | FastText | BERT |
|---|---:|---:|---:|---:|
| Temps d’entraînement | 2,2 min | 9,3 min | 6,3 min | 1,4 h |
| Accuracy | 0,763 | 0,772 | 0,773 | 0,769 |
| Loss | 0,58 | 0,482 | 0,471 | 0,483 |
| Precision | 0,754 | 0,763 | 0,760 | 0,761 |
| Recall | 0,617 | 0,789 | 0,800 | 0,784 |
| Score F1 | 0,679 | 0,776 | 0,780 | 0,772 |

Ce comparatif souligne un arbitrage essentiel : la rapidité du modèle simple, la finesse du LSTM et la haute performance — bien que coûteuse — de BERT. Ces approches s'inscrivent ainsi dans une stratégie d'industrialisation progressive et cohérente.

---

## 2. Penser le modèle comme un produit MLOps

Le principal apport du projet ne se limite pas au choix de l’algorithme. La vraie valeur vient aussi de la manière dont le système a été structuré. Un modèle de machine learning n’a de sens que s’il peut être intégré dans un cadre fiable, suivi et maintenable. C’est exactement ce que permet une démarche **MLOps**.

### 2.1 Pourquoi le MLOps change la donne

Le MLOps applique au machine learning les bonnes pratiques du génie logiciel et de l’exploitation en production. Il vise à rendre les modèles :

- **reproductibles** : relancer un entraînement dans des conditions comparables ;
- **traçables** : conserver une mémoire claire des expériences ;
- **versionnés** : savoir quelle version a été entraînée et avec quelles données ;
- **testables** : valider automatiquement le comportement du pipeline ;
- **déployables** : exposer le modèle via une API fiable ;
- **observables** : suivre ses performances après mise en production.

L’idée centrale est simple : un modèle ne doit pas être vu comme un artefact figé, mais comme un composant évolutif d’un système plus large. Les données changent, les usages changent, le contexte change. Le modèle doit donc être géré comme un produit vivant.

### 2.2 Le suivi des expériences

Le projet s’appuie sur un mécanisme de **tracking** pour enregistrer les éléments essentiels de chaque entraînement :

- paramètres utilisés ;
- architecture du modèle ;
- métriques de validation ;
- courbes de performance ;
- artefacts générés.

Ce suivi est indispensable pour comparer les runs et éviter de travailler “à l’aveugle”. Sans historique clair, il devient difficile de savoir pourquoi une version fonctionne mieux qu’une autre. Avec un bon tracking, chaque expérience alimente une base de connaissance utile à l’amélioration continue.

### Figure 2 — Tracking MLflow

![Tracking MLflow](images/comparaison_mlflow.png)

### 2.3 Le stockage et le registre des modèles

Une fois entraînés, les modèles doivent être conservés dans un espace centralisé. Cela permet de les réutiliser, de les comparer, de les redéployer ou de revenir à une version précédente en cas de besoin.

Cette organisation présente plusieurs avantages :

- réutilisation du meilleur modèle ;
- comparaison entre plusieurs versions ;
- déploiement plus propre via une API ;
- restauration rapide en cas de régression.

La logique ne consiste donc pas seulement à “sauvegarder un fichier”. Elle consiste à organiser un **cycle de vie des modèles** clair et maîtrisé.

### Figure 3 — Registre des modèles

![Registre des modèles](images/registre_modele.png)

### 2.4 La gestion des versions

Dans une logique MLOps, la version d’un modèle est aussi importante que sa performance. Elle permet de répondre à des questions très concrètes :

- quel modèle est actuellement en production ?
- quelle version a été validée ?
- sur quel jeu de données a-t-il été entraîné ?
- quel changement a introduit une régression ?

La version devient un véritable outil de gouvernance. Elle facilite le travail en équipe, sécurise les déploiements et rend possible un retour arrière si une nouvelle itération se révèle moins stable qu’attendu.

### 2.5 Les tests et la qualité logicielle

Dans un projet IA, les tests ne doivent pas se limiter aux performances du modèle. Il faut aussi vérifier les composants qui l’entourent : prétraitement, formats d’entrée et de sortie, cohérence des réponses et stabilité du pipeline.

Les tests unitaires peuvent porter sur :

- le nettoyage du texte ;
- la validité des scores retournés ;
- la cohérence des API ;
- la disponibilité des endpoints ;
- la robustesse du pipeline de prédiction.

Cette discipline évite qu’un bon modèle soit rendu inutilisable par un problème d’intégration. En pratique, la qualité du système dépend autant du code autour du modèle que du modèle lui-même.

### 2.6 Le déploiement du service

Le projet a été conçu pour être exposé sous forme de service, avec une API permettant de demander une prédiction et de remonter un feedback. Cette architecture rend le modèle accessible à différents usages : interface web, outils métier, scripts d’analyse ou supervision automatique.

Le déploiement a aussi été pensé dans une logique conteneurisée, afin de réduire les écarts entre développement et exécution. C’est un choix particulièrement pertinent en contexte MLOps, car il améliore la reproductibilité, la portabilité et la stabilité du système.

### Figure 4 — API de prédiction

![API de prédiction](images/interface_test.png)

---

## 3. Surveiller ce qui se passe une fois en production

Un modèle de sentiment n’est réellement utile que s’il continue à bien fonctionner une fois confronté aux données réelles. Or, les messages publiés en production sont rarement identiques à ceux vus pendant l’entraînement. Le suivi post-déploiement devient donc une étape essentielle.

### 3.1 Traces et feedback via Azure Application Insights

Le projet intègre une logique de **traces** remontées dans **Azure Application Insights**. Lorsqu’une prédiction semble erronée ou qu’un utilisateur signale un problème, l’événement est enregistré pour être analysé plus tard.

Cette approche permet de :

- repérer les mauvaises prédictions ;
- mesurer leur fréquence ;
- détecter des schémas récurrents ;
- mieux comprendre les cas d’échec.

En parallèle, un système de **feedback** permet aux utilisateurs de signaler explicitement les erreurs. Ce retour terrain est particulièrement précieux, car il offre une source d’information directement reliée à l’usage réel du modèle.

### Figure 5 — Monitoring Azure Application Insights

![Monitoring Azure Application Insights](images/Insights.png)

### 3.2 Le rôle des alertes

La surveillance ne se limite pas à l’observation passive. Le projet prévoit aussi une logique d’alerte en cas de dérive. Si un volume important d’erreurs est détecté sur une période courte, l’équipe peut être prévenue rapidement.

Ce mécanisme est utile pour :

- détecter un bug dans le pipeline ;
- repérer une baisse soudaine de performance ;
- identifier une évolution du langage utilisé sur Twitter ;
- éviter qu’un incident local ne se transforme en dégradation généralisée.

On ne surveille alors pas seulement une API ou un modèle, mais un service qui doit rester fiable pour ses utilisateurs.

---

## 4. Amélioration continue : analyser, corriger, réentraîner

Le monitoring n’a de valeur que s’il débouche sur une action. Un bon système de machine learning ne se contente pas d’observer : il apprend de ses erreurs.

### 4.1 Collecter les bons signaux

La première étape consiste à centraliser les informations les plus utiles :

- les prédictions émises ;
- les feedbacks utilisateurs ;
- les erreurs répétées ;
- les périodes de dégradation ;
- les types de textes les plus difficiles à traiter.

Ces signaux constituent une base d’observation indispensable pour comprendre les limites du système.

### 4.2 Lire les erreurs avec méthode

Une fois les données collectées, il faut les analyser par catégories :

- faux positifs ;
- faux négatifs ;
- tweets courts ou ambigus ;
- présence d’ironie ;
- mots nouveaux ou absents du vocabulaire ;
- bruit lexical.

Cette lecture permet de distinguer un problème de données, un problème de prétraitement ou un problème d’architecture. C’est une étape essentielle pour savoir où agir.

### 4.3 Réentraîner de manière pilotée

À partir des erreurs les plus fréquentes, il devient possible d’enrichir le dataset avec de nouveaux exemples corrigés. Le modèle est ensuite réentraîné dans un cadre contrôlé, puis comparé à la version précédente.

Le cycle d’amélioration suit alors une logique simple :

1. collecte des données de production ;
2. identification des erreurs ;
3. correction et annotation ;
4. réentraînement ;
5. validation sur un jeu de test ;
6. déploiement de la nouvelle version si elle est meilleure.

### 4.4 Vérifier qu’on améliore vraiment le système

Avant de mettre une nouvelle version en production, il faut la comparer à la précédente sur des métriques stables :

- accuracy ;
- précision ;
- rappel ;
- F1-score ;
- taux d’erreurs critiques.

L’enjeu n’est pas seulement de faire progresser un score, mais de s’assurer qu’aucun comportement sensible ne se dégrade. En production, une amélioration partielle peut masquer une régression sur des cas importants.

### Figure 6 — Flux d’amélioration continue


```mermaid
flowchart LR
    A[Modèle en production] --> B[Prédictions]
    B --> C[Traces & feedbacks]
    C --> D[Azure Application Insights]
    D --> E[Analyse des erreurs]
    E --> F[Réentraînement]
    F --> G[Validation]
    G --> H{OK ?}
    H -- Oui --> A
    H -- Non --> E

    I[Alertes] --> D
```


---

## Conclusion

Le projet Air Paradis montre qu’un système d’analyse de sentiment peut être conçu comme un véritable produit IA, et non comme une simple expérience de notebook. Les trois approches étudiées — modèle simple, LSTM et BERT — forment une progression logique entre rapidité, finesse linguistique et compréhension contextuelle.

Mais l’intérêt principal du projet réside aussi dans sa dimension **MLOps** : suivi des expériences, gestion des versions, stockage des modèles, tests, déploiement et supervision en production. Grâce à cette approche, le modèle ne s’arrête pas à l’entraînement. Il devient un service vivant, capable d’évoluer avec les données et les usages.

Pour une compagnie comme Air Paradis, c’est précisément ce type de dispositif qui apporte de la valeur : un système capable de détecter les signaux faibles, d’éclairer la décision et de s’adapter dans le temps. En résumé, une IA utile, suivie et durable.