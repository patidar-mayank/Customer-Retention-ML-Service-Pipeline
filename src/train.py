import json
import logging
import joblib
from lightgbm import LGBMClassifier
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    ARTIFACT_DIR,
    ID_COL,
    METADATA_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_PATH,
    PROD_ALIAS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REGISTERED_MODEL_NAME,
    TARGET_COL,
    TEST_SIZE,
)
from src.preprocessing import build_preprocessor

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(RAW_DATA_PATH)
    df = df.drop(columns=[ID_COL], errors="ignore")
    y = (df[TARGET_COL] == "Yes").astype(int)
    X = df.drop(columns=[TARGET_COL])
    return X, y


def find_optimal_threshold(
    y_true: np.ndarray, y_probs: np.ndarray, beta: float = 1.0
) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    fbeta_scores = (
        (1 + beta**2)
        * (precisions[:-1] * recalls[:-1])
        / np.clip((beta**2 * precisions[:-1]) + recalls[:-1], 1e-9, None)
    )
    return float(thresholds[int(np.argmax(fbeta_scores))])


def tune_hyperparameters(
    X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 30
) -> tuple[dict, float]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "eval_metric": "aucpr",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", XGBClassifier(**params)),
            ]
        )

        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1
        )
        return float(scores.mean())

    logger.info(f"Starting Optuna hyperparameter tuning ({n_trials} trials)...")
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials)
    logger.info(f"Best XGB CV PR-AUC: {study.best_value:.4f}")
    logger.info(f"Best XGB Params: {study.best_params}")
    return study.best_params, float(study.best_value)


def train(promote_to_prod: bool = True, n_trials: int = 30):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # 1. Hyperparameter tuning for XGBoost
    best_params, best_xgb_cv_pr_auc = tune_hyperparameters(
        X_train, y_train, n_trials=n_trials
    )
    model_params = {
        **best_params,
        "eval_metric": "aucpr",
        "random_state": RANDOM_STATE,
    }

    # 2. Build soft-voting ensemble (XGBoost + LightGBM + Logistic Regression)
    xgb_clf = XGBClassifier(**model_params, n_jobs=-1)
    lgbm_clf = LGBMClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    lr_clf = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE)

    ensemble = VotingClassifier(
        estimators=[("xgb", xgb_clf), ("lgbm", lgbm_clf), ("lr", lr_clf)],
        voting="soft",
        weights=[2, 2, 1],
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", ensemble),
        ]
    )

    with mlflow.start_run() as run:
        # 3. Leak-free threshold tuning using out-of-fold predictions on X_train
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        oof_probs = cross_val_predict(
            pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        ensemble_cv_pr_auc = float(average_precision_score(y_train, oof_probs))
        optimal_threshold = find_optimal_threshold(y_train.values, oof_probs, beta=1.0)

        # 4. Fit final ensemble on full X_train & evaluate on holdout X_test
        pipeline.fit(X_train, y_train)
        y_probs = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_probs >= optimal_threshold).astype(int)

        metrics = {
            "xgb_cv_pr_auc": best_xgb_cv_pr_auc,
            "ensemble_cv_pr_auc": ensemble_cv_pr_auc,
            "test_roc_auc": float(roc_auc_score(y_test, y_probs)),
            "test_pr_auc": float(average_precision_score(y_test, y_probs)),
            "test_f1_score": float(fbeta_score(y_test, y_pred, beta=1.0)),
            "optimal_threshold": optimal_threshold,
        }

        # 5. Log to MLflow
        mlflow.log_params({
            **model_params,
            "optuna_trials": n_trials,
            "model_type": "soft_voting_xgb_lgbm_lr",
            "ensemble_weights": "2-2-1",
        })
        mlflow.log_metrics(metrics)
        mlflow.set_tags({
            "dataset": RAW_DATA_PATH.name,
            "train_rows": str(len(X_train)),
            "test_rows": str(len(X_test)),
            "tuning": "optuna+ensemble",
        })

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            input_example=X_train.head(3),
            serialization_format="cloudpickle",
        )

        # 6. Promote to @champion
        if promote_to_prod:
            client = MlflowClient()
            mv = client.search_model_versions(f"run_id='{run.info.run_id}'")[0]
            client.set_registered_model_alias(
                name=REGISTERED_MODEL_NAME,
                alias=PROD_ALIAS,
                version=mv.version,
            )
            logger.info(
                f"Registered {REGISTERED_MODEL_NAME} v{mv.version} and assigned @{PROD_ALIAS}"
            )

        joblib.dump(pipeline, MODEL_PATH)
        METADATA_PATH.write_text(
            json.dumps(
                {
                    "run_id": run.info.run_id,
                    "optimal_threshold": optimal_threshold,
                    "metrics": metrics,
                },
                indent=2,
            )
        )

        logger.info(
            f"Ensemble CV PR-AUC: {ensemble_cv_pr_auc:.4f} | "
            f"Test ROC-AUC: {metrics['test_roc_auc']:.4f} | "
            f"PR-AUC: {metrics['test_pr_auc']:.4f} | "
            f"Threshold (F1): {optimal_threshold:.4f}"
        )
        logger.info("\n" + classification_report(y_test, y_pred))


if __name__ == "__main__":
    train()