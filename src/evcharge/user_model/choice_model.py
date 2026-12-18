from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from evcharge.user_model.synthetic_survey import (
    FEATURES, generate_survey, true_choice_probs)

MODEL_PATH = Path("models/choice_model.joblib")


class ChoiceModel:
    """Wraps a classifier; predict_proba returns (n, 4): CSI, CSII, CSIII, abandon."""

    def __init__(self, clf):
        self.clf = clf

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        P = np.zeros((len(X), 4))
        P[:, self.clf.classes_] = self.clf.predict_proba(X)
        return P


def _nudge_ratios(model, X):
    Z = X.copy()
    Z[:, 10:16] = 0.0
    base = model.predict_proba(Z)[:, 0].mean()
    Z[:, 13] = 1.0
    id_only = model.predict_proba(Z)[:, 0].mean()
    Z[:, 10] = 1.0
    both = model.predict_proba(Z)[:, 0].mean()
    return id_only / base, both / base


def train(n_samples=14370, seed=0, n_trees=100, save=True, verbose=False):
    df, (g_dec, g_def) = generate_survey(n_samples, seed)
    X = df[FEATURES].values
    y = df["choice"].values
    Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.2, random_state=seed)

    clf = RandomForestClassifier(
        n_estimators=n_trees, min_samples_leaf=5, n_jobs=1, random_state=seed)
    clf.fit(Xtr, ytr)
    model = ChoiceModel(clf)

    if verbose:
        true_p = true_choice_probs(Xte, g_dec, g_def)
        mse = float(np.mean((model.predict_proba(Xte) - true_p) ** 2))
        shares = np.bincount(y, minlength=4) / len(y)
        id_r, both_r = _nudge_ratios(model, Xte)
        print("Choice shares [CSI, CSII, CSIII, abandon]:", shares.round(3))
        print(f"MSE vs true probabilities: {mse:.5f}")
        print(f"Nudge effect on P(CSI) in the RF: ID x{id_r:.2f}, ID+DO x{both_r:.2f} "
              "(targets: 1.25 and 2.06)")

    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"clf": clf, "g_dec": g_dec, "g_def": g_def}, MODEL_PATH)
        print(f"Saved model to {MODEL_PATH}")
    return model


def load_choice_model(path=MODEL_PATH):
    path = Path(path)
    if not path.exists():
        return None
    return ChoiceModel(joblib.load(path)["clf"])


if __name__ == "__main__":
    train(verbose=True)
