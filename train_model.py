"""
Entraînement du modèle (version script du notebook).

Génère :
  - models/churn_model.pkl : pipeline complet (prétraitement + Régression Logistique)
  - models/metrics.json    : métriques sur le jeu de test

Lancement (depuis la racine du projet) :
    python train_model.py
"""

import os
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
)

RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'Churn_Modelling.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

TARGET = 'Exited'
NUM_COLS = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
            'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
CAT_COLS = ['Geography', 'Gender']
FEATURES = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance',
            'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            'Fichier introuvable : ' + DATA_PATH +
            '. Téléchargez Churn_Modelling.csv depuis Kaggle et placez-le dans data/.'
        )
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Chargement et nettoyage (identique au notebook)
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates(subset='CustomerId', keep='first')
    df = df.drop(columns=['RowNumber', 'CustomerId', 'Surname'])
    print('Dimensions après nettoyage :', df.shape)

    # 2. Séparation 80 % / 20 %
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # 3. Pipeline : prétraitement + Régression Logistique
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore')),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, NUM_COLS),
        ('cat', cat_transformer, CAT_COLS),
    ])
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])

    # 4. Entraînement uniquement sur le jeu d'entraînement
    model.fit(X_train, y_train)

    # 5. Évaluation sur le jeu de test
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba),
    }
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    for nom, valeur in metrics.items():
        print('{:<10} : {:.4f}'.format(nom, valeur))

    # 6. Sauvegarde du pipeline et des métadonnées
    bundle = {
        'pipeline': model,
        'features': FEATURES,
        'target': TARGET,
        'categories': {c: sorted(df[c].unique().tolist()) for c in CAT_COLS},
    }
    joblib.dump(bundle, os.path.join(MODEL_DIR, 'churn_model.pkl'))

    # 7. Sauvegarde des métriques pour l'application
    metrics_export = {k: float(v) for k, v in metrics.items()}
    metrics_export['confusion_matrix'] = cm.tolist()
    metrics_export['roc_curve'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
    metrics_export['test_size'] = int(len(y_test))
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics_export, f, indent=2)

    print('Fichiers générés dans', MODEL_DIR)
    print(' - churn_model.pkl')
    print(' - metrics.json')


if __name__ == '__main__':
    main()
