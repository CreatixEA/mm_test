# Test de MCAR

DISCLAIMER : Généré à l'aide de ChatGPT 5 : https://chatgpt.com/share/68d572ed-4bdc-8013-8c7c-e4ab7671ee31

Pour tester la capacité d'un mécanisme à distinguer des données manquantes, on simule des données à partir d'un mécanisme MCAR (manquant complètement aléatoirement) et d'un mécanisme MAR (manquant aléatoirement selon une distribution normale). On compare ensuite les résultats obtenus avec le mécanisme réel.

## Simulation

La fonction `simulate_dataset` génère un dataset avec 4000 observations et 4 colonnes cibles (Y_MCAR, Y_MAR, Y_MNAR) et 3 covariables (X1, X2, X3). Les covariables sont numériques et catégorielles. Les manquantes sont aléatoires selon des probabilités de MCAR, MAR et MNAR.

## Tests

Les tests sont les suivants:

- Logistic LR: test de manque logistique (modèle plein vs modèle nul)
- Univarié Holm: test de manque univarié (comparaison de moyennes)
- Permutation RF: test de manque non paramétrique (classification RF)
- Hotelling T²: test de manque paramétrique (comparaison des moyennes)

Chaque test est exécuté sur les 4 cibles. Les résultats sont retournés dans un DataFrame.

## Interprétation

Le tableau final contient les p-values et les décisions selon le seuil de 5%.

(rej.) : rejet de l’hypothèse MCAR pour la colonne → mécanisme non-MCAR (donc MAR ou MNAR).

(n.s.) : non-significatif → pas d’évidence contre MCAR (à interpréter avec prudence).

La première ligne “Vérité (mécanisme)” rappelle le mécanisme simulé pour chaque colonne (MCAR / MAR / MNAR).