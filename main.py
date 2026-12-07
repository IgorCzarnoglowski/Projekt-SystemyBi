import os
import pandas as pd
from sklearn.model_selection import train_test_split

from models.randomForest import train_random_forest
from models.neuralNetwork import train_mlp
from src.evaluationMetrics import evaluate_model


def load_and_prepare_data(data_dir='data', filename='seismic-bumps.csv'):
    df = pd.read_csv(os.path.join(data_dir, filename))

    df_clean = df.drop(['nbumps6', 'nbumps7', 'nbumps89'], axis=1)

    encoded_df = pd.get_dummies(
        df_clean,
        columns=['seismic', 'shift', 'seismoacoustic', 'ghazard'],
        dtype='int',
        drop_first=True
    )

    y = encoded_df['class'].copy()
    X = encoded_df.drop('class', axis=1).copy()

    return train_test_split(X, y, test_size=0.3, random_state=21, stratify=y)


if __name__ == '__main__':
    # 1. Przygotowanie danych
    X_train, X_test, y_train, y_test = load_and_prepare_data()

    # 2. Trenowanie modeli z osobnych modułów
    rf_model = train_random_forest(X_train, y_train)
    mlp_model = train_mlp(X_train, y_train)

    # 3. Ewaluacja z modułu evaluationMetrics
    results = [
        evaluate_model(rf_model, X_test, y_test, threshold=0.50, model_name="Random Forest"),
        evaluate_model(mlp_model, X_test, y_test, threshold=0.25, model_name="Sieć MLP")
    ]

    # 4. Zbiorcza tabela porównawcza
    summary_df = pd.DataFrame(results)
    print("=== PODSUMOWANIE PORÓWNAWCZE ===")
    print(summary_df.to_string(index=False))