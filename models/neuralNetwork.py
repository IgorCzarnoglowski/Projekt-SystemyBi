from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def train_mlp(X_train, y_train):
    mlp_pipeline = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            alpha=0.01,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=21
        )
    )

    mlp_pipeline.fit(X_train, y_train)
    return mlp_pipeline