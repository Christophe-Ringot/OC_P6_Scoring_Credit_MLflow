# Prêt à dépenser : modèle de scoring crédit et suivi MLflow

![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.7.0-0194E2?logo=mlflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-modèles-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-classification-189FDD)
![LightGBM](https://img.shields.io/badge/LightGBM-classification-2E7D32)
![pandas](https://img.shields.io/badge/pandas-données-150458?logo=pandas&logoColor=white)

Modèle de classification qui **estime le risque de défaut de paiement d'un client**
et aide à accorder ou refuser un crédit. Le projet couvre la préparation de
données issues de plusieurs tables, la création de variables, la comparaison de
modèles sur des classes très déséquilibrées, le choix d'un seuil de décision selon
un **coût métier** et le **suivi des expériences avec MLflow**.

> Projet 6 de la formation **AI Engineer** d'OpenClassrooms : « Initiez-vous au
> MLOps (partie 1/2) », option B.
> Le scénario (société financière Prêt à dépenser) est pédagogique.

> **À propos de ce dépôt** : il a été reconstitué à partir des livrables rendus en
> janvier 2026. Le notebook est celui d'origine, seul son nom de fichier a changé.
> Le stockage MLflow (`mlruns/`) n'a pas été conservé : il en reste quatre captures.

## Sommaire

- [Contexte](#contexte)
- [Résultats](#résultats)
- [Suivi des expériences avec MLflow](#suivi-des-expériences-avec-mlflow)
- [Démarche](#démarche)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Limites](#limites)
- [Pistes d'amélioration](#pistes-damélioration)

## Contexte

Prêt à dépenser propose des crédits à la consommation à des personnes ayant peu ou
pas d'historique de prêt. L'entreprise veut un outil de scoring qui calcule une
probabilité de défaut, puis classe la demande en crédit accordé ou refusé.

Deux contraintes métier guident le projet :

1. **Des classes très déséquilibrées** : 24 825 clients en défaut sur 307 511, soit
   **8,1 %**. Un modèle qui accorderait tous les crédits aurait 91,9 % d'accuracy
   sans détecter un seul défaut.
2. **Des erreurs qui n'ont pas le même coût** : accorder un crédit à un mauvais
   payeur (faux négatif) est supposé coûter **dix fois plus** que le refuser à un
   bon payeur (faux positif).

![Répartition de la variable cible](docs/images/distribution_cible.png)

Les modèles sont donc comparés avec ce score métier, à minimiser :

```
coût = 10 x faux négatifs + 1 x faux positifs
```

Les données sont celles de la compétition Kaggle
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk).

## Résultats

### Comparaison des modèles

Moyennes en validation croisée stratifiée à 5 plis, au seuil par défaut de 0,5 :

| Modèle                | AUC-ROC             | Rappel    | Précision | Accuracy  |
| --------------------- | ------------------- | --------- | --------- | --------- |
| Référence naïve       | 0,500 ± 0,000       | 0,000     | 0,000     | 0,919     |
| Régression logistique | 0,647 ± 0,003       | 0,560     | 0,125     | 0,648     |
| LightGBM              | 0,778 ± 0,004       | 0,690     | 0,181     | 0,724     |
| XGBoost               | 0,777 ± 0,004       | 0,671     | 0,186     | 0,737     |
| **XGBoost optimisé**  | **0,781 ± 0,003**   | **0,678** | **0,189** | **0,738** |

- **Les modèles de boosting se détachent nettement** de la régression logistique.
- **XGBoost et LightGBM sont au coude à coude** : leur écart d'AUC (0,001) est plus
  petit que la variation entre les plis.
- **L'optimisation apporte un gain modeste** : l'AUC passe de 0,777 à 0,781.
- **L'AUC reste sous 0,82**, le niveau au-delà duquel la consigne invite à
  soupçonner un surapprentissage.

### Coût métier

Le seuil de décision est choisi parmi 80 valeurs, de 0,10 à 0,89, pour minimiser le
coût. Ces coûts sont **mesurés sur les données d'entraînement**, donc optimistes :

| Modèle                | Seuil retenu | Faux négatifs | Faux positifs | Coût        |
| --------------------- | ------------ | ------------- | ------------- | ----------- |
| Référence naïve       | 0,10         | 24 825        | 0             | 248 250     |
| Régression logistique | 0,50         | 10 744        | 98 684        | 206 124     |
| LightGBM              | 0,50         | 6 389         | 76 734        | 140 624     |
| XGBoost               | 0,51         | 6 257         | 68 964        | **131 534** |
| XGBoost optimisé      | non conservé | 6 615         | 65 983        | 132 133     |

Pour une vision plus réaliste, le coût peut être estimé à partir du rappel et de la
précision en validation croisée, au seuil de 0,5. Ce calcul a été ajouté pour ce
README :

| Modèle                | Coût estimé en validation croisée | Écart avec la référence naïve |
| --------------------- | --------------------------------- | ----------------------------- |
| Régression logistique | environ 206 500                   | - 17 %                        |
| XGBoost               | environ 154 500                   | - 38 %                        |
| LightGBM              | environ 154 200                   | - 38 %                        |
| **XGBoost optimisé**  | **environ 152 300**               | **- 39 %**                    |

XGBoost optimisé arrive en tête, de peu. Son coût légèrement plus élevé sur
l'entraînement n'est donc pas un recul : il colle moins aux données apprises.

### Ce que le modèle fait des demandes

![Matrice de confusion du modèle XGBoost optimisé](docs/images/matrice_confusion_xgboost_optimise.png)

Sur les données d'entraînement, le modèle optimisé repère 18 210 défauts sur 24 825
(73 %). La contrepartie est forte : environ **quatre refus sur cinq** concernent un
client qui aurait remboursé. C'est la conséquence directe du rapport de coût de
10 pour 1.

## Suivi des expériences avec MLflow

Chaque entraînement est enregistré dans MLflow pour être comparé et retrouvé :

| Élément        | Contenu                                                                                         |
| -------------- | ----------------------------------------------------------------------------------------------- |
| Expériences    | `baseline_models` pour les premiers modèles, `3_optimization` pour le modèle optimisé            |
| Paramètres     | hyperparamètres de chaque modèle                                                                |
| Métriques      | AUC, accuracy, rappel, précision et F1, par pli et en moyenne ; seuil retenu et coût métier       |
| Graphiques     | matrice de confusion, courbe ROC, coût selon le seuil, importance des 20 premières variables     |
| Traçabilité    | version des données, graine aléatoire, étape, type de modèle, métadonnées au format JSON         |

![Liste des runs de l'expérience baseline_models](docs/images/mlflow_baseline_models.png)

<details>
<summary>Autres captures : expérience d'optimisation et détail du run retenu</summary>

![Expérience 3_optimization](docs/images/mlflow_optimisation.png)

![Métriques et tags du run XGBoost optimisé](docs/images/mlflow_run_xgboost_optimise.png)

</details>

## Démarche

```mermaid
flowchart TB
    A[Demandes de crédit<br/>307 511 clients, 122 colonnes] --> E
    B[Crédits dans<br/>d'autres établissements] --> D[Agrégation<br/>par client]
    C[Demandes précédentes<br/>et échéances payées] --> D
    D --> E[Jointures à gauche<br/>176 colonnes]
    E --> F[Encodage, 10 nouvelles variables<br/>et imputation]
    F --> G[Comparaison de 4 modèles<br/>validation croisée à 5 plis]
    G --> H[Seuil de décision<br/>coût métier minimal]
    H --> I[Optimisation de XGBoost<br/>RandomizedSearchCV]
    G -.-> M[(MLflow)]
    H -.-> M
    I -.-> M
```

1. **Exploration** : dimensions, clés de jointure, doublons, répartition de la cible
   et valeurs manquantes des tables. Aucune ligne dupliquée trouvée.
2. **Agrégation et jointures** : l'historique de chaque client est résumé sur une
   ligne (nombre, somme, moyenne, minimum, maximum), soit 54 variables ajoutées
   sans perdre ni dupliquer de client.
3. **Valeurs manquantes** : les colonnes vides à plus de 70 % devaient être retirées,
   mais aucune ne dépasse ce seuil (maximum 69,9 %). Les valeurs manquantes sont
   remplacées par la médiane.
4. **Création de variables** : 10 ajouts, dont le crédit et l'annuité rapportés au
   revenu, l'âge, l'ancienneté dans l'emploi, le revenu par personne et le nombre de
   documents fournis. Le modèle reçoit 184 variables.
5. **Déséquilibre des classes** : pondération de la classe minoritaire
   (`class_weight`, `scale_pos_weight`) et plis stratifiés.
6. **Optimisation** : 20 combinaisons d'hyperparamètres tirées au hasard, en
   validation croisée à 3 plis, selon l'AUC.

<details>
<summary>Colonnes avec le plus de valeurs manquantes</summary>

![Vingt colonnes avec le plus de valeurs manquantes](docs/images/valeurs_manquantes.png)

</details>

## Structure du projet

```
.
├── scoring_credit.ipynb      # notebook complet : données, modèles, suivi MLflow
├── docs/images/              # captures MLflow et figures issues du notebook
├── requirements.txt          # dépendances, reconstituées depuis les imports
└── README.md
```

Les dossiers `data/`, `mlruns/` et `preprocessing_artifacts/` sont créés en local et
ignorés par Git.

## Installation

### Prérequis

| Outil                                                           | Version | Utilité                  |
| --------------------------------------------------------------- | ------- | ------------------------ |
| [Python](https://www.python.org/downloads/release/python-3119/) | 3.11    | exécuter le notebook     |
| Compte [Kaggle](https://www.kaggle.com/)                        |         | télécharger les données  |
| VS Code (extension Jupyter) ou équivalent                       | récent  | ouvrir le notebook       |

Aucun GPU n'est nécessaire, mais les tables dépassent 50 millions de lignes au
total : prévoir une machine avec beaucoup de mémoire.

### 1. Cloner le dépôt

```bash
git clone https://github.com/Christophe-Ringot/OC_P6_Scoring_Credit_MLflow.git
cd OC_P6_Scoring_Credit_MLflow
```

### 2. Installer les dépendances

```bash
python -m venv .venv
source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Les versions d'origine n'ont pas été conservées, sauf celle de MLflow. Cette liste
n'a pas été retestée avec le notebook.

### 3. Récupérer les données

Accepter les règles de la compétition sur
[Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data), puis placer ces
fichiers dans un dossier `data/` à la racine :

```
application_train.csv    bureau.csv            credit_card_balance.csv
application_test.csv     bureau_balance.csv    installments_payments.csv
previous_application.csv POS_CASH_balance.csv
```

## Utilisation

Le notebook contient ses résultats et se lit sur GitHub sans rien exécuter, sauf
pour les trois dernières cellules (optimisation et prédictions), enregistrées sans
sortie. Les chiffres du modèle optimisé viennent des captures MLflow d'un run du
29 décembre 2025.

Pour le relancer, exécuter les cellules dans l'ordre, puis ouvrir l'interface MLflow
depuis la racine du projet :

```bash
mlflow ui --backend-store-uri ./mlruns
```

Elle est alors disponible sur `http://localhost:5000`.

## Limites

- **Seuil et coût mesurés sur l'entraînement** : il n'y a pas de jeu de test avec
  étiquettes mis de côté. Pour XGBoost, l'AUC passe de 0,832 sur l'entraînement à
  0,777 en validation croisée, signe d'un surapprentissage modéré.
- **Interprétabilité partielle** : l'importance globale des variables est enregistrée
  dans MLflow, mais il n'y a pas d'explication client par client.
- **MLOps limité au suivi** : le registre de modèles et le déploiement avec MLflow ne
  figurent pas dans les livrables.
- **Historique incomplet** : les cartes de crédit, les prêts POS et le détail mensuel
  des crédits externes sont explorés, mais pas utilisés par les modèles.
- **Régression logistique désavantagée** : ses variables ne sont pas normalisées et
  les catégories sont encodées par de simples numéros.
- **Coût théorique** : le rapport de 10 pour 1 est une hypothèse, à remplacer par les
  pertes et marges réelles.
- **Usage sensible** : le modèle utilise notamment l'âge, le genre et la situation
  familiale. Un usage réel demanderait une analyse des biais, un cadre RGPD et une
  décision humaine.

## Pistes d'amélioration

- Choisir le seuil sur des prédictions hors entraînement et garder un jeu de test
  final.
- Optimiser directement le coût métier plutôt que l'AUC, pour XGBoost et LightGBM.
- Ajouter SHAP pour expliquer chaque décision au chargé d'études.
- Réunir prétraitement et modèle dans un seul pipeline scikit-learn.
- Enregistrer le modèle dans le registre MLflow et tester son déploiement.
- Exploiter les trois tables d'historique non utilisées.

## Auteur

**Christophe Ringot** : [GitHub](https://github.com/Christophe-Ringot) ·
[Hugging Face](https://huggingface.co/christophe-ringot)
