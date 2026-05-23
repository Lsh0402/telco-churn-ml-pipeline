# Telco 고객 이탈 모델 학습·평가 및 실험 비교 모듈 (STEP 05)
"""STEP 05 - Model Training & Evaluation + Experiment Comparison.

[A] 모델 비교 — 서로 다른 계열의 두 분류 모델을 같은 데이터로 학습·평가.
    모델 A. Logistic Regression (선형 기준 모델, 스케일링 후 학습)
    모델 B. XGBoost            (부스팅 앙상블, 비선형·상호작용 포착)
    평가 지표: Accuracy / Precision / Recall / F1-score / ROC-AUC (5종 전부).
    클래스 불균형(약 3:1)은 LogReg=class_weight, XGBoost=scale_pos_weight로 보정.

[B] 실험 비교 — 전처리 조합(결측치/인코딩/스케일링/Feature Selection)별 성능 비교.
    실험   결측치        인코딩    스케일링   Feature Selection
    Base   없음          없음      없음       없음
    Exp-1  Mean          One-Hot   Standard   X
    Exp-2  Median        Label     MinMax     O
    Exp-3  Most Frequent One-Hot   Robust     O
    전처리 효과가 드러나도록 평가 모델은 Logistic Regression으로 고정한다.

[C] GridSearchCV 튜닝 — 두 모델의 하이퍼파라미터를 교차검증으로 탐색.

막대그래프는 output/step05/ 에 저장된다.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    LabelEncoder, StandardScaler, MinMaxScaler, RobustScaler,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
from xgboost import XGBClassifier

from step01_data_prep import load_data, TARGET_COLUMN
from step04_feature_selection import build_feature_matrix

OUTPUT_DIR = os.path.join("output", "step05")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

RANDOM_STATE = 42
METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]


def _save(name):
    """현재 figure를 OUTPUT_DIR에 저장하고 닫는다."""
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# [A] 모델 비교 (Logistic Regression vs XGBoost)
# ──────────────────────────────────────────────────────────────────────────────

def get_models(y_train):
    """비교할 두 모델을 생성한다. 클래스 불균형 보정 포함."""
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / pos  # 양성(이탈) 가중치 = 음성수/양성수

    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced",
                           random_state=RANDOM_STATE),
    )
    xgb = XGBClassifier(
        n_estimators=300, learning_rate=0.1, max_depth=4,
        subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight, eval_metric="logloss",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    return {"Logistic Regression": logreg, "XGBoost": xgb}


def evaluate_model(model, X_tr, X_te, y_tr, y_te):
    """모델 학습 후 5종 지표를 dict로 반환한다."""
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    return {
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred),
        "F1": f1_score(y_te, pred),
        "ROC-AUC": roc_auc_score(y_te, proba),
    }


def plot_model_comparison(results):
    """모델별 5종 지표 그룹 막대그래프."""
    models = list(results.keys())
    colors = ["steelblue", "coral"]

    x = range(len(METRIC_NAMES))
    width = 0.35
    _, ax = plt.subplots(figsize=(10, 5))
    for i, name in enumerate(models):
        vals = [results[name][m] for m in METRIC_NAMES]
        bars = ax.bar([p + i * width for p in x], vals, width,
                      label=name, color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(METRIC_NAMES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("점수")
    ax.set_title("모델 성능 비교 — Logistic Regression vs XGBoost")
    ax.legend()
    plt.tight_layout()
    _save("01_model_comparison.png")


def run_model_comparison():
    """[A] 두 모델을 학습·평가하고 비교표·그래프를 출력한다."""
    X, y = build_feature_matrix()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    print("#" * 78)
    print("[A] 모델 비교 (Logistic Regression vs XGBoost)")
    print(f"변수 수: {X.shape[1]}개, 학습/평가 분할: {len(X_tr)} / {len(X_te)}")

    results = {}
    for name, model in get_models(y_tr).items():
        print("=" * 78)
        print(f"[{name}] 학습 및 평가")
        metrics = evaluate_model(model, X_tr, X_te, y_tr, y_te)
        results[name] = metrics
        for m in METRIC_NAMES:
            print(f"  {m:<10}: {metrics[m]:.4f}")

    print("=" * 78)
    print("[모델 성능 비교]")
    print("  " + f"{'모델':<22}" + "".join(f"{m:>11}" for m in METRIC_NAMES))
    for name, m in results.items():
        print("  " + f"{name:<22}" + "".join(f"{m[k]:>11.4f}" for k in METRIC_NAMES))

    plot_model_comparison(results)


# ──────────────────────────────────────────────────────────────────────────────
# [B] 전처리 조합 실험 비교 (Base / Exp-1 / Exp-2 / Exp-3)
# ──────────────────────────────────────────────────────────────────────────────

FS_TOP_N = 15                       # Feature Selection 시 상위 변수 개수
NUMERIC_CONT = ["tenure", "MonthlyCharges", "TotalCharges"]  # 스케일링 대상
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

# (이름, 결측치, 인코딩, 스케일링, FeatureSelection)
EXPERIMENTS = [
    ("Base",  None,            None,     None,       False),
    ("Exp-1", "mean",          "onehot", "standard", False),
    ("Exp-2", "median",        "label",  "minmax",   True),
    ("Exp-3", "most_frequent", "onehot", "robust",   True),
]


def prepare_xy(impute, encoding):
    """결측치 처리 + 인코딩까지 적용한 (X, y)를 만든다 (스케일링·FS 제외)."""
    df = load_data()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=["customerID"])

    if impute is None:
        df = df.dropna(subset=["TotalCharges"])           # 대체 안 함 -> 행 제거
    else:
        df["TotalCharges"] = SimpleImputer(strategy=impute).fit_transform(df[["TotalCharges"]])

    y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    feat = df.drop(columns=[TARGET_COLUMN])
    cat_cols = feat.select_dtypes(exclude=["number"]).columns.tolist()

    if encoding is None:
        X = feat.drop(columns=cat_cols)                   # 수치형만 사용
    elif encoding == "onehot":
        X = pd.get_dummies(feat, columns=cat_cols, drop_first=True)
        bool_cols = X.select_dtypes("bool").columns
        X[bool_cols] = X[bool_cols].astype(int)
    elif encoding == "label":
        X = feat.copy()
        for col in cat_cols:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    return X, y


def apply_scaling(X_tr, X_te, scaling):
    """연속형 수치 컬럼에만 스케일러를 적용한다(train에 fit, test는 transform)."""
    if scaling is None:
        return X_tr, X_te
    num_cols = [c for c in NUMERIC_CONT if c in X_tr.columns]
    scaler = SCALERS[scaling]()
    X_tr = X_tr.copy()
    X_te = X_te.copy()
    X_tr[num_cols] = scaler.fit_transform(X_tr[num_cols])
    X_te[num_cols] = scaler.transform(X_te[num_cols])
    return X_tr, X_te


def apply_feature_selection(X_tr, X_te, y_tr, do_fs):
    """Random Forest 중요도 상위 FS_TOP_N개 변수만 남긴다(train에 fit)."""
    if not do_fs:
        return X_tr, X_te
    rf = RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE,
        class_weight="balanced", n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)
    importance = pd.Series(rf.feature_importances_, index=X_tr.columns)
    top = importance.sort_values(ascending=False).head(FS_TOP_N).index.tolist()
    return X_tr[top], X_te[top]


def run_experiment(impute, encoding, scaling, do_fs):
    """한 실험 조합을 학습·평가하고 (지표 dict, 변수 수)를 반환한다."""
    X, y = prepare_xy(impute, encoding)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    X_tr, X_te = apply_scaling(X_tr, X_te, scaling)
    X_tr, X_te = apply_feature_selection(X_tr, X_te, y_tr, do_fs)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                             random_state=RANDOM_STATE)
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    proba = clf.predict_proba(X_te)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred),
        "F1": f1_score(y_te, pred),
        "ROC-AUC": roc_auc_score(y_te, proba),
    }
    return metrics, X_tr.shape[1]


def plot_experiment_comparison(results):
    """실험별 Accuracy / F1 / ROC-AUC 그룹 막대그래프."""
    show = ["Accuracy", "F1", "ROC-AUC"]
    names = list(results.keys())
    colors = ["gray", "steelblue", "seagreen", "coral"]

    x = range(len(show))
    width = 0.2
    _, ax = plt.subplots(figsize=(10, 5))
    for i, name in enumerate(names):
        vals = [results[name][m] for m in show]
        bars = ax.bar([p + i * width for p in x], vals, width,
                      label=name, color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks([p + 1.5 * width for p in x])
    ax.set_xticklabels(show)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("점수")
    ax.set_title("전처리 조합별 성능 비교 (Base / Exp-1 / Exp-2 / Exp-3, 모델=LogReg)")
    ax.legend()
    plt.tight_layout()
    _save("02_experiment_comparison.png")


def run_experiment_comparison():
    """[B] 전처리 조합 4종을 실행하고 비교표·그래프를 출력한다."""
    print("#" * 78)
    print("[B] 전처리 조합 실험 비교 (Base / Exp-1 / Exp-2 / Exp-3)")
    label = {None: "없음", "mean": "Mean", "median": "Median",
             "most_frequent": "Most-Freq", "onehot": "One-Hot", "label": "Label",
             "standard": "Standard", "minmax": "MinMax", "robust": "Robust"}
    print(f"  {'실험':<7}{'결측치':<16}{'인코딩':<10}{'스케일링':<12}{'FeatureSel':<10}")
    for name, imp, enc, sca, fs in EXPERIMENTS:
        print(f"  {name:<7}{label[imp]:<16}{label[enc]:<10}{label[sca]:<12}"
              f"{'O' if fs else 'X':<10}")

    results = {}
    n_feats = {}
    for name, imp, enc, sca, fs in EXPERIMENTS:
        metrics, n = run_experiment(imp, enc, sca, fs)
        results[name] = metrics
        n_feats[name] = n
        print("=" * 78)
        print(f"[{name}] 변수 {n}개 / " +
              ", ".join(f"{m}={metrics[m]:.4f}" for m in METRIC_NAMES))

    print("=" * 78)
    print("[성능 비교표]")
    print("  " + f"{'실험':<7}{'변수수':>6}" + "".join(f"{m:>11}" for m in METRIC_NAMES))
    for name in results:
        print("  " + f"{name:<7}{n_feats[name]:>6}" +
              "".join(f"{results[name][m]:>11.4f}" for m in METRIC_NAMES))

    plot_experiment_comparison(results)


# ──────────────────────────────────────────────────────────────────────────────
# [C] GridSearchCV 하이퍼파라미터 튜닝 (가점)
# ──────────────────────────────────────────────────────────────────────────────

def run_gridsearch():
    """[C] 두 모델을 GridSearchCV(5-fold, ROC-AUC)로 튜닝하고 결과를 출력한다."""
    X, y = build_feature_matrix()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    spw = int((y_tr == 0).sum()) / int((y_tr == 1).sum())

    searches = {
        "Logistic Regression": (
            make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, class_weight="balanced",
                                   random_state=RANDOM_STATE),
            ),
            {"logisticregression__C": [0.1, 1, 10]},
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE,
                          n_jobs=-1, scale_pos_weight=spw),
            {"max_depth": [3, 4], "n_estimators": [200, 300],
             "learning_rate": [0.05, 0.1]},
        ),
    }

    print("#" * 78)
    print("[C] GridSearchCV 하이퍼파라미터 튜닝 (5-fold, scoring=ROC-AUC)")
    for name, (estimator, grid) in searches.items():
        gs = GridSearchCV(estimator, grid, scoring="roc_auc", cv=5, n_jobs=-1)
        gs.fit(X_tr, y_tr)
        test_auc = roc_auc_score(y_te, gs.predict_proba(X_te)[:, 1])
        print("=" * 78)
        print(f"[{name}] 최적 파라미터: {gs.best_params_}")
        print(f"  CV ROC-AUC = {gs.best_score_:.4f}, Test ROC-AUC = {test_auc:.4f}")


def main():
    run_model_comparison()        # [A] 모델 비교
    run_experiment_comparison()   # [B] 전처리 조합 실험 비교
    run_gridsearch()              # [C] GridSearchCV 튜닝 (가점)

    print("#" * 78)
    print(f"STEP 05 완료. 이미지 저장 위치: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
