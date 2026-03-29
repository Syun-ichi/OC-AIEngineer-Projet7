# ✈️ Vers une maîtrise de l’image de marque : le projet **Air Paradis**

Dans le secteur aérien, la réputation d’une compagnie peut évoluer en quelques heures, voire en quelques minutes. Un retard de vol, une réponse client maladroite ou un message viral peuvent rapidement déclencher une vague de critiques sur les réseaux sociaux. Pour **Air Paradis**, la surveillance de l’opinion publique n’est donc pas un luxe : c’est un enjeu stratégique.

C’est dans cette logique qu’a été conçu un **prototype d’analyse de sentiment sur Twitter**, pensé pour transformer un flux massif de messages en informations exploitables. L’objectif n’était pas seulement de prédire si un tweet est positif ou négatif, mais de bâtir une solution crédible, mesurable et industrialisable. En bref : faire de l’IA utile, robuste et maintenable.

---

## 🎯 Objectif du projet

Le projet Air Paradis répond à une problématique simple :

> **Comment identifier automatiquement le ton émotionnel des tweets pour anticiper les signaux faibles et mieux gérer l’e-réputation ?**

Cette question ouvre plusieurs usages concrets :

- détecter rapidement un début de crise ;
- mesurer l’impact d’une campagne marketing ;
- prioriser les retours clients à traiter ;
- suivre la perception globale de la marque ;
- comparer différents types de modèles de NLP.

Le prototype a donc été conçu comme une **chaîne complète**, allant du nettoyage des données jusqu’au suivi des modèles en production.

---

## 🧠 Une approche en trois niveaux

Pour répondre à ce besoin, trois familles de modèles ont été explorées. L’idée était de comparer plusieurs compromis entre simplicité, performance et coût de calcul.

### 1) Modèle simple : **TF-IDF + régression logistique**

C’est l’approche la plus rapide à mettre en place. Le texte est d’abord nettoyé, puis transformé en représentation numérique grâce à **TF-IDF** (*Term Frequency – Inverse Document Frequency*). Ensuite, un modèle de **régression logistique** est entraîné pour prédire le sentiment.

#### Pourquoi ce choix ?
- entraînement très rapide ;
- modèle léger ;
- résultats souvent solides sur des textes courts ;
- bonne interprétabilité.

#### Limites
- perte du contexte ;
- difficulté à gérer l’ironie, les négations ou les formulations ambigües ;
- vision “sac de mots” qui ignore l’ordre des termes.

> **En résumé :** excellent point de départ, mais insuffisant si l’on veut capturer les subtilités du langage naturel.

---

### 2) Modèle avancé : **LSTM + embeddings pré-entraînés**

Pour aller plus loin, le projet s’est orienté vers le **Deep Learning** avec une architecture **LSTM** (*Long Short-Term Memory*). Ce type de réseau est particulièrement adapté aux séquences de texte, car il peut mieux exploiter l’ordre des mots et les dépendances dans une phrase.

Afin d’enrichir la représentation des mots, deux types d’**embeddings** ont été testés :

- **GloVe**
- **fastText**

#### GloVe
GloVe fournit des représentations vectorielles apprises sur de grands corpus. Il capture de bonnes relations sémantiques entre les mots.

#### fastText
fastText va plus loin en s’appuyant sur des sous-parties de mots, ce qui est utile pour gérer :
- les fautes de frappe ;
- les mots rares ;
- les abréviations fréquentes dans les tweets.

#### Pourquoi le LSTM est intéressant ?
- il prend en compte la structure séquentielle ;
- il comprend mieux le contexte local ;
- il surpasse souvent les approches classiques sur des textes courts.

> **Résultat global :** le modèle LSTM s’est révélé être un très bon compromis entre performance et coût d’exécution.

---

### 3) Modèle de référence : **BERT**

Enfin, le projet a évalué une approche plus ambitieuse avec **BERT**, plus précisément une version allégée de type **DistilBERT**. Les modèles de cette famille ont profondément changé le traitement automatique du langage, car ils comprennent un mot en fonction de son contexte.

Par exemple, dans une phrase comme :

- “ce vol n’était pas mal”
- “le service n’est pas incroyable”

la signification dépend fortement du contexte global, ce qu’un modèle contextuel gère beaucoup mieux qu’une approche classique.

#### Atouts de BERT
- excellente compréhension contextuelle ;
- meilleure capture des nuances linguistiques ;
- solide référence pour comparer les autres modèles.

#### Inconvénients
- plus lourd ;
- plus lent à entraîner ;
- plus coûteux à déployer ;
- moins adapté à une contrainte forte de calcul.

> **En pratique :** BERT joue ici le rôle de *gold standard*, utile pour la comparaison, mais pas forcément le meilleur choix pour une production légère.

---

## 🧹 Préparer les données : la vraie bataille

Dans un projet NLP, la qualité des données est souvent plus déterminante que la sophistication du modèle. Les tweets sont des textes très bruités : ils contiennent des URLs, des mentions, des hashtags, des abréviations, des répétitions, des emojis, et parfois des formulations très familières.

Le pipeline de préparation des données a donc consisté à :

- charger un très grand dataset Twitter ;
- harmoniser l’encodage ;
- sélectionner uniquement les colonnes utiles ;
- convertir les labels en format binaire ;
- supprimer les lignes vides ou invalides ;
- répartir les données en ensembles d’entraînement, de validation et de test ;
- appliquer un prétraitement linguistique adapté.

### Le prétraitement textuel
L’objectif était de transformer les tweets en entrées plus propres et plus cohérentes, sans supprimer les informations réellement utiles.

Ce prétraitement inclut généralement :
- la suppression des éléments parasites ;
- la normalisation des textes ;
- la réduction du bruit lexical ;
- éventuellement la lemmatisation ou le stemming ;
- le retrait des stopwords selon le cas d’usage.

> **Point important :** trop nettoyer peut faire perdre de l’information, pas assez nettoyer peut noyer le modèle dans le bruit. Tout l’enjeu est de trouver le bon équilibre.

---

## 📊 Résultats comparés

Les différents modèles ont permis d’évaluer plusieurs niveaux de performance, avec des compromis différents.

| Modèle | Atout principal | Limite principale |
|---|---|---|
| TF-IDF + régression logistique | Rapide et interprétable | Peu sensible au contexte |
| LSTM + GloVe | Bonne compréhension séquentielle | Entraînement plus coûteux |
| LSTM + fastText | Gère mieux les mots rares | Performances variables selon le corpus |
| BERT | Très forte compréhension contextuelle | Modèle lourd et plus lent |

### Ce qu’on retient
- **Le modèle simple** est idéal comme base robuste et rapide.
- **Le LSTM** offre un excellent compromis pour aller plus loin.
- **BERT** sert de référence haute performance, mais son coût opérationnel est plus élevé.

Autrement dit, le “meilleur” modèle ne dépend pas uniquement de son score, mais aussi du contexte de déploiement.

---

## 🛠️ La valeur ajoutée du MLOps

Le projet ne s’arrête pas à l’entraînement des modèles. Une fois qu’un système d’IA commence à servir dans un contexte métier réel, il faut pouvoir le suivre, le versionner, le comparer et le maintenir. C’est là qu’intervient le **MLOps**.

### Pourquoi le MLOps est essentiel ?
Parce qu’un modèle IA n’est pas un objet figé. Il peut :
- se dégrader avec le temps ;
- rencontrer de nouvelles données ;
- subir une dérive de performance ;
- nécessiter de nouveaux entraînements.

### Les briques mises en place
- **Tracking des expériences** : pour conserver les hyperparamètres, les métriques et les courbes.
- **Versionnement des modèles** : pour suivre précisément les évolutions.
- **Sauvegarde des artefacts** : pour faciliter le réemploi et les comparaisons.
- **Organisation des runs** : pour éviter les tests “à l’aveugle”.

> **Résultat :** les expérimentations deviennent traçables, reproductibles et comparables.

---

## 🚀 Du notebook au produit

Le vrai défi d’un projet IA n’est pas uniquement d’obtenir un bon score dans un notebook. C’est de transformer ce résultat en solution exploitable dans la durée.

Pour cela, le projet Air Paradis a été pensé avec une logique d’industrialisation :

- séparation claire entre les étapes de préparation, entraînement et évaluation ;
- sauvegarde locale des modèles ;
- suivi des versions dans un registre ;
- préparation à un déploiement ultérieur ;
- capacité à réentraîner plus facilement.

Cette approche permet d’éviter le piège classique du “modèle de démonstration” qui fonctionne une fois, mais qui devient difficile à maintenir ensuite.

---

## 📡 Supervision et amélioration continue

Un modèle de sentiment en production doit être surveillé. Pourquoi ? Parce que le langage évolue, les usages changent, les expressions se transforment et le contexte métier n’est jamais complètement stable.

### Les risques à surveiller
- apparition de nouveaux hashtags ;
- changements dans le vocabulaire ;
- hausse des faux positifs ou faux négatifs ;
- baisse progressive des performances ;
- cas mal classés à répétition.

### La boucle d’amélioration
Le système doit permettre de :

1. **identifier les erreurs** ;
2. **analyser les causes** ;
3. **corriger les données ou la modélisation** ;
4. **réentraîner une nouvelle version** ;
5. **valider la nouvelle version avant déploiement**.

Cette logique de feedback continu est essentielle pour garder le modèle pertinent dans le temps.

---

## ✅ Ce que ce projet démontre

Le projet Air Paradis illustre plusieurs bonnes pratiques majeures en IA appliquée :

- commencer par un modèle simple pour établir une base de comparaison ;
- tester des approches plus avancées pour capturer le contexte ;
- mesurer les performances de façon rigoureuse ;
- comparer précision, rappel, F1-score et coût d’exécution ;
- penser à la maintenance dès la phase de conception ;
- intégrer une vraie logique MLOps.

En réalité, le projet montre qu’un système de sentiment analysis n’est pas seulement un exercice de classification. C’est aussi un **produit data**, avec des contraintes de qualité, de suivi, d’évolutivité et d’exploitation.

---

## 🌟 Conclusion

Air Paradis avait besoin d’un outil capable d’analyser la tonalité des tweets pour mieux protéger son image de marque. Le prototype réalisé répond à cette ambition en combinant :

- une **préparation rigoureuse des données** ;
- plusieurs **approches de modélisation** ;
- une comparaison claire entre modèles simples, LSTM et BERT ;
- et une **démarche MLOps** pour rendre le tout durable.

Au final, la leçon principale est simple :

> **Un bon modèle IA n’est pas seulement celui qui obtient le meilleur score. C’est celui qui répond le mieux au besoin réel, avec le bon niveau de complexité.**

Pour Air Paradis, cela signifie disposer d’un système capable de suivre l’opinion publique, de repérer les signaux faibles et d’aider les équipes à réagir plus vite, avec plus de précision et moins d’effort manuel.