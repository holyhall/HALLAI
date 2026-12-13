import lightgbm as lgb
import numpy as np

from .research import classes


def fit_trees(c, s, threads=4):
    tr, va = s.splits["train"], s.splits["validation"]
    params = {
        "n_estimators": 150,
        "learning_rate": 0.04,
        "num_leaves": getattr(c, "leaves", 15),
        "min_child_samples": getattr(c, "min_child", 20),
        "n_jobs": threads,
        "random_state": c.seed,
        "verbosity": -1,
    }
    models = []
    for j in range(len(s.offsets)):
        X, y = s.x[tr], s.y[tr, j]
        reg = lgb.LGBMRegressor(**params).fit(
            X,
            y,
            eval_X=s.x[va],
            eval_y=s.y[va, j],
            callbacks=[lgb.early_stopping(12, verbose=False)],
        )
        labels = classes(y)
        clf = None
        if len(set(labels)) > 1:
            clf = lgb.LGBMClassifier(**params).fit(X, labels)
        models.append(
            (
                reg,
                clf,
                np.bincount(labels, minlength=3) + 1,
                np.quantile(y - reg.predict(X), [0.1, 0.5, 0.9]),
            )
        )
    return models
