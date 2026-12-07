from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold


def train_random_forest(X_train, y_train):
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
    print(f"[Random Forest] Najlepsze parametry: {rand_search.best_params_}\n")

    return rand_search.best_estimator_