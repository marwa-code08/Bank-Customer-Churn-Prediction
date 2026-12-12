# Bank Customer Churn Prediction

Projet universitaire de Data Science : analyse des clients d'une banque, prédiction de leur départ (*churn*) avec une **Régression Logistique**, et restitution dans une application web **Streamlit**.

## Structure du projet

```text
Bank_Customer_Churn/
│
├── notebook/
│   └── Bank_Customer_Churn_Prediction.ipynb   # Les six étapes du processus Data Science
│
├── data/
│   └── Churn_Modelling.csv                    # Dataset réel Kaggle (à télécharger, voir ci-dessous)
│
├── models/
│   ├── churn_model.pkl                        # Pipeline entraîné (généré par le notebook)
│   └── metrics.json                           # Métriques du jeu de test (généré par le notebook)
│
├── app/
│   └── app.py                                 # Application Streamlit (4 pages)
│
├── requirements.txt
└── README.md
```

## 1. Données

Le dataset est **réel** et provient de Kaggle :

- Dataset : *Bank Customer Churn – Churn Modelling*
- Lien : https://www.kaggle.com/datasets/shubhammeshram579/bank-customer-churn-prediction
- Fichier : `Churn_Modelling.csv`
- Variable cible : `Exited` (0 = client resté, 1 = client parti)

Téléchargez le fichier depuis Kaggle puis placez-le dans le dossier `data/`.

## 2. Installation

Prérequis : Python 3.10 à 3.12.

```bash
# Se placer à la racine du projet
cd Bank_Customer_Churn

# Créer un environnement virtuel
python -m venv venv

# Activer l'environnement
# Windows :
venv\Scripts\activate
# macOS / Linux :
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt
```

## 3. Étape A : entraîner le modèle (notebook)

Le modèle doit être généré **avant** de lancer l'application.

**Option 1 : Google Colab**

1. Ouvrez `notebook/Bank_Customer_Churn_Prediction.ipynb` dans Google Colab (*Fichier > Importer un notebook*).
2. Exécutez les cellules dans l'ordre (*Exécution > Tout exécuter*).
3. Lorsque la cellule d'import apparaît, sélectionnez `Churn_Modelling.csv`.
4. Dans le panneau de fichiers à gauche, téléchargez `models/churn_model.pkl` et `models/metrics.json`.
5. Placez ces deux fichiers dans le dossier `models/` du projet local.

**Option 2 : Jupyter en local**

```bash
pip install jupyter
jupyter notebook notebook/Bank_Customer_Churn_Prediction.ipynb
```

Exécutez toutes les cellules. Les fichiers `churn_model.pkl` et `metrics.json` sont alors créés automatiquement dans `models/`.

## 4. Étape B : lancer l'application Streamlit

Depuis la racine du projet, avec l'environnement virtuel activé :

```bash
streamlit run app/app.py
```

L'application s'ouvre dans le navigateur à l'adresse http://localhost:8501.

Pages disponibles :

1. **Dashboard** : nombre de clients, clients partis, taux de churn, répartition et indicateurs Business.
2. **Analyse des clients** : taux de churn selon le pays, le genre, l'âge, l'activité et le nombre de produits, avec filtres interactifs.
3. **Prédiction du churn** : formulaire de saisie d'un client, probabilité de churn et interprétation.
4. **Performance du modèle** : Accuracy, Precision, Recall, F1-score, ROC-AUC, matrice de confusion et courbe ROC.

## 5. Cohérence entre le notebook et l'application

- L'application **ne réentraîne aucun modèle** : elle charge `churn_model.pkl`.
- Le fichier `.pkl` contient le **pipeline complet** (imputation, standardisation, encodage *one-hot*, Régression Logistique), donc les mêmes transformations sont appliquées à la prédiction.
- Les variables sont envoyées dans le même ordre que pendant l'entraînement (liste `features` stockée dans le `.pkl`).
- Les métriques affichées sur la page 4 proviennent de `metrics.json`, écrit par le notebook.
- Le notebook vérifie à la fin que le `.pkl` rechargé produit exactement les mêmes prédictions que le modèle en mémoire.

## 6. Points d'attention

- **Version de scikit-learn :** un fichier `.pkl` doit être chargé avec la même version de scikit-learn que celle utilisée pour l'entraîner. C'est pourquoi `requirements.txt` fixe les versions.
- **Pas de fuite de données :** le prétraitement est appris uniquement sur le jeu d'entraînement (80 %), grâce au pipeline.
- **Données réelles uniquement :** aucune donnée n'est générée artificiellement.

## 7. Auteure

Projet réalisé dans le cadre d'un Master en Data Science.
