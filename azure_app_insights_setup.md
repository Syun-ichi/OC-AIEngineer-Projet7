# Configuration Azure Application Insights

## 1. Créer une ressource Application Insights

1. Aller sur le portail Azure
2. Créer une nouvelle ressource "Application Insights"
3. Noter la **Connection String**

## 2. Configuration des alertes

Dans Azure Application Insights:

1. Aller dans "Alerts" > "Create" > "Alert rule"
2. Signal type: Custom log search
3. Query:
```kusto
traces
| where message contains "Prédiction incorrecte"
| summarize count() by bin(timestamp, 5m)
| where count >= 3
```
4. Alert logic: Count > 3
5. Evaluation period: 5 minutes
6. Action group: Créer un groupe d'action avec email/SMS

## 3. Variables d'environnement Azure Web App

Dans Azure Portal > Web App > Configuration > Application settings:

- `APPLICATIONINSIGHTS_CONNECTION_STRING`: Votre connection string

## 4. Code d'amélioration continue

Voir `docs/improvement_strategy.md` pour la stratégie d'amélioration du modèle basée sur les feedbacks.

