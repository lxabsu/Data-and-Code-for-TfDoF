import json
import os
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import scipy.stats as stats
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


class Config:
    train_file: str = "data/train.xlsx"
    test_file: str = "data/test.xlsx"
    save_dir: str = "outputs"

    target_col: str = "outcome"
    cat_cols: list[str] = ["Computed_Zone"]
    dummy_cols: list[str] = ["f1", "f2", "f3", "f4"]
    cont_cols: list[str] = ["Baseline(90/45) | gt_binary"]
    rename_map: dict[str, str] = {"1": "f1", "2": "f2", "3": "f3", "4": "f4"}

    optuna_trials: int = 50
    outer_cv: int = 5
    calib_cv: int = 5
    random_state: int = 42

    models_to_test: list[str] = [
        "LogisticRegression",
        "RandomForest",
        "LightGBM",
        "XGBoost",
        "SVM",
    ]


def load_and_preprocess(cfg: Config):
    df_train = pd.read_excel(cfg.train_file)
    df_test = pd.read_excel(cfg.test_file)

    df_train = df_train.rename(columns=cfg.rename_map)
    df_test = df_test.rename(columns=cfg.rename_map)

    all_features = cfg.cat_cols + cfg.dummy_cols + cfg.cont_cols
    x_train = df_train[all_features].copy()
    x_test = df_test[all_features].copy()
    y_train = df_train[cfg.target_col].astype(int)
    y_test = df_test[cfg.target_col].astype(int)

    x_train[cfg.dummy_cols] = x_train[cfg.dummy_cols].fillna(0)
    x_test[cfg.dummy_cols] = x_test[cfg.dummy_cols].fillna(0)

    x_train = pd.get_dummies(x_train, columns=cfg.cat_cols, dtype=float)
    x_test = pd.get_dummies(x_test, columns=cfg.cat_cols, dtype=float)

    train_columns = x_train.columns.tolist()
    x_test = x_test.reindex(columns=train_columns, fill_value=0)

    return x_train, y_train, x_test, y_test, train_columns


def build_preprocessor(dummy_cols: list[str], cont_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("dummy", SimpleImputer(strategy="constant", fill_value=0), dummy_cols),
            (
                "cont",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                cont_cols,
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def build_full_pipeline(
    model_name: str,
    model_params: dict,
    scale_pos_weight: float,
    dummy_cols: list[str],
    cont_cols: list[str],
    random_state: int,
) -> Pipeline:
    preprocessor = build_preprocessor(dummy_cols, cont_cols)
    model_registry = {
        "XGBoost": lambda p: xgb.XGBClassifier(
            **p,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=random_state,
        ),
        "LightGBM": lambda p: lgb.LGBMClassifier(
            **p,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        ),
        "RandomForest": lambda p: RandomForestClassifier(
            **p,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "LogisticRegression": lambda p: LogisticRegression(
            **p,
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "SVM": lambda p: SVC(
            **p,
            class_weight="balanced",
            probability=True,
            max_iter=3000,
            random_state=random_state,
        ),
    }
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", model_registry[model_name](model_params)),
        ]
    )


def suggest_params(trial: optuna.Trial, model_name: str) -> dict:
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
    if model_name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
        }
    if model_name == "RandomForest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 5, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
    if model_name == "LogisticRegression":
        return {
            "C": trial.suggest_float("C", 1e-3, 10, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l2"]),
            "solver": "saga",
        }
    if model_name == "SVM":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e3, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "linear"]),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        }
    raise ValueError(f"Unsupported model: {model_name}")


def run_model_pipeline(
    model_name: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    scale_pos_weight: float,
    cfg: Config,
) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model_name)
        pipeline = build_full_pipeline(
            model_name,
            params,
            scale_pos_weight,
            cfg.dummy_cols,
            cfg.cont_cols,
            cfg.random_state,
        )
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.random_state)
        aucs = []
        for tr_idx, va_idx in skf.split(x_train, y_train):
            pipeline.fit(x_train.iloc[tr_idx], y_train.iloc[tr_idx])
            probs = pipeline.predict_proba(x_train.iloc[va_idx])[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[va_idx], probs))
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=cfg.optuna_trials, show_progress_bar=False)
    best_params = study.best_trial.params

    best_pipeline = build_full_pipeline(
        model_name,
        best_params,
        scale_pos_weight,
        cfg.dummy_cols,
        cfg.cont_cols,
        cfg.random_state,
    )
    inner_calibrated = CalibratedClassifierCV(
        best_pipeline, method="isotonic", cv=cfg.calib_cv
    )
    oof_probs = cross_val_predict(
        inner_calibrated, x_train, y_train, cv=cfg.outer_cv, method="predict_proba"
    )[:, 1]

    thresholds = np.linspace(0.05, 0.95, 400)
    f1_macros = [
        f1_score(y_train, (oof_probs >= t).astype(int), average="macro", zero_division=0)
        for t in thresholds
    ]
    best_threshold = float(thresholds[int(np.argmax(f1_macros))])

    cv_auc = roc_auc_score(y_train, oof_probs)

    final_calibrated = CalibratedClassifierCV(
        build_full_pipeline(
            model_name,
            best_params,
            scale_pos_weight,
            cfg.dummy_cols,
            cfg.cont_cols,
            cfg.random_state,
        ),
        method="isotonic",
        cv=cfg.calib_cv,
    )
    final_calibrated.fit(x_train, y_train)

    y_probs_train = final_calibrated.predict_proba(x_train)[:, 1]
    train_auc = roc_auc_score(y_train, y_probs_train)

    y_probs_test = final_calibrated.predict_proba(x_test)[:, 1]
    y_pred_test = (y_probs_test >= best_threshold).astype(int)

    test_auc = roc_auc_score(y_test, y_probs_test)
    test_pr_auc = average_precision_score(y_test, y_probs_test)
    test_brier = brier_score_loss(y_test, y_probs_test)

    return {
        "Model": model_name,
        "Test_AUC": round(test_auc, 4),
        "Test_PR_AUC": round(test_pr_auc, 4),
        "CV_AUC": round(cv_auc, 4),
        "Train_AUC": round(train_auc, 4),
        "F1_Macro": round(
            f1_score(y_test, y_pred_test, average="macro", zero_division=0), 4
        ),
        "Recall_Macro": round(
            recall_score(y_test, y_pred_test, average="macro", zero_division=0), 4
        ),
        "Precision_Macro": round(
            precision_score(y_test, y_pred_test, average="macro", zero_division=0), 4
        ),
        "F1_Weighted": round(
            f1_score(y_test, y_pred_test, average="weighted", zero_division=0), 4
        ),
        "Recall_Weighted": round(
            recall_score(y_test, y_pred_test, average="weighted", zero_division=0), 4
        ),
        "Precision_Weighted": round(
            precision_score(y_test, y_pred_test, average="weighted", zero_division=0), 4
        ),
        "Accuracy": round(accuracy_score(y_test, y_pred_test), 4),
        "Balanced_Accuracy": round(balanced_accuracy_score(y_test, y_pred_test), 4),
        "Test_Brier_Score": round(test_brier, 4),
        "Best_Threshold": round(best_threshold, 4),
        "Best_Params": best_params,
        "_trained_model": final_calibrated,
        "_y_probs_test": y_probs_test,
        "_y_pred_test": y_pred_test,
    }


def compute_mcnemar_test(pred_a: np.ndarray, pred_b: np.ndarray, y_true: np.ndarray) -> dict:
    b = int(np.sum((pred_a == y_true) & ~(pred_b == y_true)))
    c = int(np.sum(~(pred_a == y_true) & (pred_b == y_true)))
    if (b + c) == 0:
        return {"b": b, "c": c, "statistic": None, "p_value": None}
    stat = ((abs(b - c) - 1) ** 2) / (b + c)
    p_value = float(1.0 - stats.chi2.cdf(stat, 1))
    return {"b": b, "c": c, "statistic": float(stat), "p_value": p_value}


def main(cfg: Config | None = None):
    if cfg is None:
        cfg = Config()

    os.makedirs(cfg.save_dir, exist_ok=True)
    x_train, y_train, x_test, y_test, train_columns = load_and_preprocess(cfg)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    results_list = []
    models_dict = {}

    for m_name in cfg.models_to_test:
        res = run_model_pipeline(
            m_name, x_train, y_train, x_test, y_test, scale_pos_weight, cfg
        )
        models_dict[m_name] = {
            "_trained_model": res.pop("_trained_model"),
            "_y_probs_test": res.pop("_y_probs_test"),
            "_y_pred_test": res.pop("_y_pred_test"),
            "best_params": res.pop("Best_Params"),
        }
        results_list.append(res)

    if not results_list:
        return None

    df_results = (
        pd.DataFrame(results_list)
        .sort_values(by=["Test_AUC", "Test_PR_AUC"], ascending=[False, False])
        .reset_index(drop=True)
    )

    display_cols = [
        "Model",
        "Test_AUC",
        "Test_PR_AUC",
        "CV_AUC",
        "Train_AUC",
        "F1_Macro",
        "Recall_Macro",
        "Precision_Macro",
        "F1_Weighted",
        "Accuracy",
        "Balanced_Accuracy",
        "Test_Brier_Score",
        "Best_Threshold",
    ]
    df_results[display_cols].to_csv(
        os.path.join(cfg.save_dir, "leaderboard.csv"), index=False
    )

    plot_data = {"y_true": y_test.values}
    for name in df_results["Model"]:
        plot_data[name] = models_dict[name]["_y_probs_test"]
    pd.DataFrame(plot_data).to_csv(
        os.path.join(cfg.save_dir, "predictions_for_plotting.csv"), index=False
    )

    all_params_dict = {
        name: models_dict[name]["best_params"] for name in df_results["Model"]
    }
    with open(
        os.path.join(cfg.save_dir, "all_models_best_params.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(all_params_dict, f, indent=4)

    mcnemar_result = None
    if len(df_results) >= 2:
        best_model = df_results.iloc[0]["Model"]
        second_model = df_results.iloc[1]["Model"]
        mcnemar_result = compute_mcnemar_test(
            models_dict[best_model]["_y_pred_test"],
            models_dict[second_model]["_y_pred_test"],
            y_test.values,
        )

    best_name = df_results.iloc[0]["Model"]
    joblib.dump(
        models_dict[best_name]["_trained_model"],
        os.path.join(cfg.save_dir, f"best_{best_name}_calibrated.pkl"),
    )
    with open(
        os.path.join(cfg.save_dir, "best_model_config.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "champion_model": best_name,
                "optimal_threshold": float(df_results.iloc[0]["Best_Threshold"]),
                "rename_map": cfg.rename_map,
                "cat_cols": cfg.cat_cols,
                "dummy_cols": cfg.dummy_cols,
                "train_columns": train_columns,
            },
            f,
            indent=4,
        )

    return {
        "leaderboard": df_results[display_cols],
        "mcnemar": mcnemar_result,
        "best_params": all_params_dict,
    }


def predict_new_data(new_df: pd.DataFrame, save_dir: str) -> np.ndarray:
    config_path = os.path.join(save_dir, "best_model_config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    model_path = os.path.join(
        save_dir, f"best_{config['champion_model']}_calibrated.pkl"
    )
    model = joblib.load(model_path)

    df = new_df.copy()
    if "rename_map" in config:
        df = df.rename(columns=config["rename_map"])

    df = pd.get_dummies(df, columns=config["cat_cols"], dtype=float)

    for col in config["dummy_cols"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    df = df.reindex(columns=config["train_columns"], fill_value=0)

    probs = model.predict_proba(df)[:, 1]
    return (probs >= config["optimal_threshold"]).astype(int)


if __name__ == "__main__":
    main()


#%%vaep xT
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import scipy.stats as stats
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


class Config:
    train_file: str = "data/train.xlsx"
    test_file: str = "data/test.xlsx"

    target_col: str = "xT_value_binary"
    cat_cols: list[str] = ["Computed_Zone"]
    cont_cols: list[str] = ["Baseline(90/45) | gt_binary"]

    optuna_trials: int = 50
    outer_cv: int = 5
    calib_cv: int = 5
    random_state: int = 42

    models_to_test: list[str] = [
        "LogisticRegression",
        "RandomForest",
        "LightGBM",
        "XGBoost",
        "SVM",
    ]


def load_and_preprocess(cfg: Config):
    df_train = pd.read_excel(cfg.train_file)
    df_test = pd.read_excel(cfg.test_file)

    for col in cfg.cat_cols:
        df_train[col] = df_train[col].astype(str)
        df_test[col] = df_test[col].astype(str)

    all_features = cfg.cat_cols + cfg.cont_cols
    x_train = df_train[all_features].copy()
    x_test = df_test[all_features].copy()
    y_train = df_train[cfg.target_col].astype(int)
    y_test = df_test[cfg.target_col].astype(int)

    x_train = pd.get_dummies(x_train, columns=cfg.cat_cols, dtype=float)
    x_test = pd.get_dummies(x_test, columns=cfg.cat_cols, dtype=float)

    train_columns = x_train.columns.tolist()
    x_test = x_test.reindex(columns=train_columns, fill_value=0)

    return x_train, y_train, x_test, y_test, train_columns


def build_preprocessor(cont_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cont", SimpleImputer(strategy="median"), cont_cols),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def build_full_pipeline(
    model_name: str,
    model_params: dict,
    scale_pos_weight: float,
    cont_cols: list[str],
    random_state: int,
) -> Pipeline:
    preprocessor = build_preprocessor(cont_cols)
    model_registry = {
        "XGBoost": lambda p: xgb.XGBClassifier(
            **p,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=random_state,
        ),
        "LightGBM": lambda p: lgb.LGBMClassifier(
            **p,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        ),
        "RandomForest": lambda p: RandomForestClassifier(
            **p,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "LogisticRegression": lambda p: LogisticRegression(
            **p,
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "SVM": lambda p: SVC(
            **p,
            class_weight="balanced",
            probability=True,
            max_iter=3000,
            random_state=random_state,
        ),
    }
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", model_registry[model_name](model_params)),
        ]
    )


def suggest_params(trial: optuna.Trial, model_name: str) -> dict:
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
    if model_name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
        }
    if model_name == "RandomForest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 5, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
    if model_name == "LogisticRegression":
        return {
            "C": trial.suggest_float("C", 1e-3, 10, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l2"]),
            "solver": "saga",
        }
    if model_name == "SVM":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e3, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "linear"]),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        }
    raise ValueError(f"Unsupported model: {model_name}")


def run_model_pipeline(
    model_name: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    scale_pos_weight: float,
    cfg: Config,
) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model_name)
        pipeline = build_full_pipeline(
            model_name,
            params,
            scale_pos_weight,
            cfg.cont_cols,
            cfg.random_state,
        )
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.random_state)
        aucs = []
        for tr_idx, va_idx in skf.split(x_train, y_train):
            pipeline.fit(x_train.iloc[tr_idx], y_train.iloc[tr_idx])
            probs = pipeline.predict_proba(x_train.iloc[va_idx])[:, 1]
            aucs.append(roc_auc_score(y_train.iloc[va_idx], probs))
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=cfg.optuna_trials, show_progress_bar=False)
    best_params = study.best_trial.params

    best_pipeline = build_full_pipeline(
        model_name,
        best_params,
        scale_pos_weight,
        cfg.cont_cols,
        cfg.random_state,
    )
    inner_calibrated = CalibratedClassifierCV(
        best_pipeline, method="isotonic", cv=cfg.calib_cv
    )
    oof_probs = cross_val_predict(
        inner_calibrated, x_train, y_train, cv=cfg.outer_cv, method="predict_proba"
    )[:, 1]

    thresholds = np.linspace(0.05, 0.95, 400)
    f1_macros = [
        f1_score(y_train, (oof_probs >= t).astype(int), average="macro", zero_division=0)
        for t in thresholds
    ]
    best_threshold = float(thresholds[int(np.argmax(f1_macros))])
    cv_auc = roc_auc_score(y_train, oof_probs)

    final_calibrated = CalibratedClassifierCV(
        build_full_pipeline(
            model_name,
            best_params,
            scale_pos_weight,
            cfg.cont_cols,
            cfg.random_state,
        ),
        method="isotonic",
        cv=cfg.calib_cv,
    )
    final_calibrated.fit(x_train, y_train)

    y_probs_train = final_calibrated.predict_proba(x_train)[:, 1]
    train_auc = roc_auc_score(y_train, y_probs_train)

    y_probs_test = final_calibrated.predict_proba(x_test)[:, 1]
    y_pred_test = (y_probs_test >= best_threshold).astype(int)

    test_auc = roc_auc_score(y_test, y_probs_test)
    test_pr_auc = average_precision_score(y_test, y_probs_test)
    test_brier = brier_score_loss(y_test, y_probs_test)

    return {
        "metrics": {
            "Model": model_name,
            "Test_AUC": round(test_auc, 4),
            "Test_PR_AUC": round(test_pr_auc, 4),
            "CV_AUC": round(cv_auc, 4),
            "Train_AUC": round(train_auc, 4),
            "F1_Macro": round(
                f1_score(y_test, y_pred_test, average="macro", zero_division=0), 4
            ),
            "Recall_Macro": round(
                recall_score(y_test, y_pred_test, average="macro", zero_division=0), 4
            ),
            "Precision_Macro": round(
                precision_score(y_test, y_pred_test, average="macro", zero_division=0), 4
            ),
            "F1_Weighted": round(
                f1_score(y_test, y_pred_test, average="weighted", zero_division=0), 4
            ),
            "Recall_Weighted": round(
                recall_score(y_test, y_pred_test, average="weighted", zero_division=0), 4
            ),
            "Precision_Weighted": round(
                precision_score(y_test, y_pred_test, average="weighted", zero_division=0), 4
            ),
            "Accuracy": round(accuracy_score(y_test, y_pred_test), 4),
            "Balanced_Accuracy": round(balanced_accuracy_score(y_test, y_pred_test), 4),
            "Test_Brier_Score": round(test_brier, 4),
            "Best_Threshold": round(best_threshold, 4),
        },
        "best_params": best_params,
        "y_probs_test": y_probs_test,
        "y_pred_test": y_pred_test,
    }


def compute_mcnemar_test(pred_a: np.ndarray, pred_b: np.ndarray, y_true: np.ndarray) -> dict:
    b = int(np.sum((pred_a == y_true) & ~(pred_b == y_true)))
    c = int(np.sum(~(pred_a == y_true) & (pred_b == y_true)))
    if (b + c) == 0:
        return {"b": b, "c": c, "statistic": None, "p_value": None}
    stat = ((abs(b - c) - 1) ** 2) / (b + c)
    p_value = float(1.0 - stats.chi2.cdf(stat, 1))
    return {"b": b, "c": c, "statistic": float(stat), "p_value": p_value}


def main(cfg: Config | None = None):
    if cfg is None:
        cfg = Config()

    x_train, y_train, x_test, y_test, _ = load_and_preprocess(cfg)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    metrics_rows = []
    model_outputs = {}

    for m_name in cfg.models_to_test:
        out = run_model_pipeline(
            m_name, x_train, y_train, x_test, y_test, scale_pos_weight, cfg
        )
        metrics_rows.append(out["metrics"])
        model_outputs[m_name] = out

    df_leaderboard = (
        pd.DataFrame(metrics_rows)
        .sort_values(by=["Test_AUC", "Test_PR_AUC"], ascending=[False, False])
        .reset_index(drop=True)
    )

    mcnemar_result = None
    if len(df_leaderboard) >= 2:
        top1 = df_leaderboard.iloc[0]["Model"]
        top2 = df_leaderboard.iloc[1]["Model"]
        mcnemar_result = compute_mcnemar_test(
            model_outputs[top1]["y_pred_test"],
            model_outputs[top2]["y_pred_test"],
            y_test.values,
        )

    return {
        "leaderboard": df_leaderboard,
        "mcnemar": mcnemar_result,
        "best_params": {
            name: model_outputs[name]["best_params"] for name in df_leaderboard["Model"]
        },
        "test_probs": {
            name: model_outputs[name]["y_probs_test"] for name in df_leaderboard["Model"]
        },
    }


if __name__ == "__main__":
    main()
