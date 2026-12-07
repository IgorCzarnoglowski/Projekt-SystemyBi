# Data Processing
import pandas as pd
import os

# Modelling
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import RandomizedSearchCV, train_test_split, StratifiedKFold
from scipy.stats import randint



DATA_DIR = 'data'
df = pd.read_csv(os.path.join(DATA_DIR, 'seismic-bumps.csv'))

df_full_columns = df.drop(['nbumps6', 'nbumps7', 'nbumps89'], axis=1)

#One hot encoding
encoded_df = pd.get_dummies(df_full_columns, columns=['seismic', 'shift', 'seismoacoustic', 'ghazard'], dtype='int') #drop_first=True gdy będe trenował sieci neuronowe

# Rozdzielenie na treningowy dataset i testowy dataset
y = encoded_df['class'].copy()
X = encoded_df.drop('class', axis = 1).copy()

X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, random_state=21, stratify=y)
#shuffle jest niezbęde, ponieważ zbiór jest posortowany czasowo, dlatego jak pozmieniamy to trening moze byc na zmianie 101, a test na 102
# co zaburzy wyniki


def random_forest(X_train, y_train, X_test):
    base_clf = RandomForestClassifier(random_state=21)

    param_dist = {
        'n_estimators': randint(100, 500),
        'max_depth': randint(3, 15),
        'min_samples_split': randint(2, 10),
        'min_samples_leaf': randint(1, 5),
        'class_weight': ['balanced', 'balanced_subsample', None]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=21)

    rand_search = RandomizedSearchCV(
        estimator=base_clf,
        param_distributions=param_dist,
        n_iter=20,
        cv=cv,
        scoring='f1',
        n_jobs=-1,
        random_state=21
    )

    rand_search.fit(X_train, y_train)

    best_clf = rand_search.best_estimator_
    predictions = best_clf.predict(X_test)

    print("Najlepsze parametry:", rand_search.best_params_)
    print(f"Najlepszy wynik F1 (CV): {rand_search.best_score_:.4f}")

    return best_clf, predictions


if __name__ == '__main__':
    clf, y_pred = random_forest(X_train, y_train, X_test)
    print(classification_report(y_test, y_pred))



