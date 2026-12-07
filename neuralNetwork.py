# Data Processing
import pandas as pd
import os

#Modelling
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, average_precision_score
from sklearn.model_selection import train_test_split


DATA_DIR = 'data'
df = pd.read_csv(os.path.join(DATA_DIR, 'seismic-bumps.csv'))

df_full_columns = df.drop(['nbumps6', 'nbumps7', 'nbumps89'], axis=1)

#One hot encoding
encoded_df = pd.get_dummies(df_full_columns, columns=['seismic', 'shift', 'seismoacoustic', 'ghazard'], dtype='int',
                            drop_first=True) #drop_first=True gdy będe trenował sieci neuronowe

# Rozdzielenie na treningowy dataset i testowy dataset
y = encoded_df['class'].copy()
X = encoded_df.drop('class', axis = 1).copy()

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, random_state=21, stratify=y)


def mlp(X_train, y_train, X_test, y_test):
    mlp_pipeline = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),  # 2 warstwy ukryte: 64 i 32 neurony
            activation='relu',
            solver='adam',
            alpha=0.01,  # regularyzacja L2 (chroni przed overfitingiem)
            max_iter=500,
            early_stopping=True,  # zatrzymuje trening, gdy wynik walidacyjny przestaje rosnąć
            validation_fraction=0.15,
            random_state=21
        )
    )

    mlp_pipeline.fit(X_train, y_train)

    # Ponieważ MLPClassifier nie ma class_weight='balanced', obniżamy próg z 0.5 na np. 0.25
    y_probability = mlp_pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_probability >= 0.25).astype(int)

    print(f"PR-AUC: {average_precision_score(y_test, y_probability):.4f}")

    return mlp_pipeline, y_pred, y_probability

if __name__ == '__main__':
    pipeline, y_pred, y_probability = mlp(X_train, y_train, X_test, y_test)

    print(classification_report(y_test,y_pred))