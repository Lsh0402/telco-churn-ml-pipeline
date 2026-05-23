
"""STEP 03 - Feature Engineering.

전처리 기법별 비교 실험
  3-1. 결측치 처리 비교 (Mean / Median / Drop NA)
  3-2. 범주형 인코딩 비교 (Label Encoding / One-Hot Encoding)
  3-3. 스케일링 비교 (StandardScaler / MinMaxScaler / RobustScaler)
  3-4. 파생 변수 생성 (tenure_group / charges_ratio)
  각 단계별 비교 결과를 콘솔과 output/step03/ 에 저장한다.

위 기법들을 하나로 엮은 sklearn Pipeline 객체 구현
  파생변수 -> (수치형) 평균 대체 + StandardScaler / (범주형) One-Hot -> LogReg
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import (
    FunctionTransformer, LabelEncoder, OneHotEncoder,
    StandardScaler, MinMaxScaler, RobustScaler,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

from step01_data_prep import load_data, TARGET_COLUMN

RANDOM_STATE = 42

OUTPUT_DIR = os.path.join("output", "step03")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def _save(name):
    """현재 figure를 OUTPUT_DIR에 저장하고 닫는다."""
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {path}")


def prep(df):
    """기본 전처리: TotalCharges 숫자 변환, customerID 제거."""
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    return out.drop(columns=["customerID"])


# ──────────────────────────────────────────────────────────────────────────────
# 3-1. 결측치 처리 비교
# ──────────────────────────────────────────────────────────────────────────────

def compare_imputation(df):
    """[3-1] 결측치 처리 비교 (Mean / Median / Drop NA).

    TotalCharges는 연속형 변수이므로 평균/중앙값 대체가 적합하다.
    Drop NA(행 제거)까지 포함해 '대체값 차이'와 '데이터 손실'이라는
    두 가지 트레이드오프를 비교.
    """
    print("=" * 60)
    print("[3-1] 결측치 처리 비교")
    n_missing = int(df["TotalCharges"].isna().sum())
    mean_val = df["TotalCharges"].mean()
    median_val = df["TotalCharges"].median()
    n_after_drop = len(df) - n_missing

    print(f"  TotalCharges 결측치: {n_missing}건 (전체 {len(df)}건 중)")
    print(f"  Mean   : 대체값 {mean_val:.2f}   (행 수 {len(df)} 유지)")
    print(f"  Median : 대체값 {median_val:.2f}   (행 수 {len(df)} 유지)")
    print(f"  Drop NA: 행 제거          (행 수 {len(df)} -> {n_after_drop})")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 왼쪽: 대체값 비교 (Mean vs Median). Drop NA는 대체값이 없으므로 제외.
    fill_vals = {"Mean": mean_val, "Median": median_val}
    bars = axes[0].bar(list(fill_vals.keys()), list(fill_vals.values()),
                       color=["steelblue", "coral"], width=0.5)
    for bar, val in zip(bars, fill_vals.values()):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                     f"{val:.1f}", ha="center", va="bottom", fontsize=10)
    axes[0].set_title("대체값 비교 (Mean vs Median)")
    axes[0].set_ylabel("TotalCharges 대체값")
    axes[0].set_ylim(0, max(fill_vals.values()) * 1.2)

    # 오른쪽: 제거되는 행 수 비교 (Drop NA만 손실 발생)
    dropped = {"Mean": 0, "Median": 0, "Drop NA": n_missing}
    bars = axes[1].bar(list(dropped.keys()), list(dropped.values()),
                       color=["steelblue", "coral", "seagreen"], width=0.5)
    for bar, val in zip(bars, dropped.values()):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                     str(val), ha="center", va="bottom", fontsize=10)
    axes[1].set_title(f"제거되는 행 수 (Drop NA만 {n_missing}건 손실)")
    axes[1].set_ylabel("제거 행 수")
    axes[1].set_ylim(0, max(n_missing * 1.4, 1))

    fig.suptitle("결측치 처리 비교 — Mean / Median / Drop NA", fontsize=13)
    plt.tight_layout()
    _save("01_imputation_comparison.png")


# ──────────────────────────────────────────────────────────────────────────────
# 3-2. 범주형 인코딩 비교
# ──────────────────────────────────────────────────────────────────────────────

def compare_encoding(df):
    """[3-2] 범주형 인코딩 비교 (Label Encoding / One-Hot Encoding).

    컬럼 수 변화 및 샘플 매핑을 비교.
    """
    print("=" * 60)
    print("[3-2] 범주형 인코딩 비교")

    # 결측치 먼저 처리
    df_base = df.copy()
    imp = SimpleImputer(strategy="mean")
    df_base["TotalCharges"] = imp.fit_transform(df_base[["TotalCharges"]])

    # Label Encoding
    df_le = df_base.copy()
    le = LabelEncoder()
    for col in CATEGORICAL_COLS + [TARGET_COLUMN]:
        df_le[col] = le.fit_transform(df_le[col].astype(str))

    # One-Hot Encoding
    df_ohe = pd.get_dummies(df_base, columns=CATEGORICAL_COLS, drop_first=False)

    n_orig = df_base.shape[1]
    n_le   = df_le.shape[1]
    n_ohe  = df_ohe.shape[1]

    print(f"  원본 컬럼 수       : {n_orig}")
    print(f"  Label Encoding    : {n_le}  (컬럼 수 동일, 값만 정수로 변환)")
    print(f"  One-Hot Encoding  : {n_ohe}  (+{n_ohe - n_orig}개 컬럼 추가)")

    # Label Encoding
    le_ex = LabelEncoder().fit(df_base["gender"])
    print(f"\n  Label Encoding 예시 (gender):")
    for cls, idx in zip(le_ex.classes_, le_ex.transform(le_ex.classes_)):
        print(f"    {cls} -> {idx}")

    # One-Hot Encoding
    ohe_cols = [c for c in df_ohe.columns if c.startswith("gender_")]
    print(f"\n  One-Hot Encoding 예시 (gender): {ohe_cols}")

    # 컬럼 수 비교 바차트
    shapes = {"원본": n_orig, "Label\nEncoding": n_le, "One-Hot\nEncoding": n_ohe}
    _, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(list(shapes.keys()), list(shapes.values()),
                  color=["gray", "steelblue", "coral"], width=0.5)
    for bar, val in zip(bars, shapes.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(val), ha="center", va="bottom", fontsize=11)
    ax.set_title("범주형 인코딩 비교 — 인코딩 방법별 컬럼 수")
    ax.set_ylabel("컬럼 수")
    ax.set_ylim(0, max(shapes.values()) * 1.15)
    plt.tight_layout()
    _save("02_encoding_comparison.png")


# ──────────────────────────────────────────────────────────────────────────────
# 3-3. 스케일링 비교
# ──────────────────────────────────────────────────────────────────────────────

def compare_scaling(df):
    """[3-3] 스케일링 비교 (StandardScaler / MinMaxScaler / RobustScaler).

    수치형 3개 변수에 각 스케일러를 적용하고 분포 변화를 Boxplot으로 비교.
    """
    print("=" * 60)
    print("[3-3] 스케일링 비교")

    df_sc = df.copy()
    imp = SimpleImputer(strategy="mean")
    df_sc["TotalCharges"] = imp.fit_transform(df_sc[["TotalCharges"]])

    scalers = {
        "원본": None,
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
    }

    fig, axes = plt.subplots(len(scalers), 3, figsize=(14, 4 * len(scalers)))

    for row_idx, (name, scaler) in enumerate(scalers.items()):
        if scaler is None:
            data = df_sc[NUMERIC_COLS].values
        else:
            data = scaler.fit_transform(df_sc[NUMERIC_COLS])
        df_tmp = pd.DataFrame(data, columns=NUMERIC_COLS)

        stats = df_tmp.describe().loc[["mean", "std", "min", "max"]]
        print(f"\n  [{name}]")
        print(stats.round(3).to_string())

        for col_idx, col in enumerate(NUMERIC_COLS):
            ax = axes[row_idx][col_idx]
            sns.boxplot(y=df_tmp[col], ax=ax, color="steelblue")
            if row_idx == 0:
                ax.set_title(col, fontsize=11)
            ax.set_ylabel(name if col_idx == 0 else "", fontsize=9)

    fig.suptitle("스케일링 비교 — 수치형 변수 Boxplot (행: 스케일러, 열: 변수)", fontsize=13)
    plt.tight_layout()
    _save("03_scaling_comparison.png")


# ──────────────────────────────────────────────────────────────────────────────
# 3-4. 파생 변수 생성
# ──────────────────────────────────────────────────────────────────────────────

def create_derived_features(df):
    """[3-4] 파생 변수 생성 (tenure_group / charges_ratio).

    - tenure_group  : 가입 기간을 단기/중기/장기 3그룹으로 범주화.
    - charges_ratio : TotalCharges / (tenure × MonthlyCharges) — 실제 vs 예상 누적 청구 비율.
    """
    print("=" * 60)
    print("[3-4] 파생 변수 생성")

    df_feat = df.copy()
    imp = SimpleImputer(strategy="mean")
    df_feat["TotalCharges"] = imp.fit_transform(df_feat[["TotalCharges"]])

    # 파생변수 1: tenure_group
    df_feat["tenure_group"] = pd.cut(
        df_feat["tenure"],
        bins=[0, 12, 36, df_feat["tenure"].max()],
        labels=["단기(0-12)", "중기(13-36)", "장기(37+)"],
        include_lowest=True,
    )

    # 파생변수 2: charges_ratio (tenure=0이면 비율 무의미하므로 1.0 고정)
    expected = df_feat["tenure"] * df_feat["MonthlyCharges"]
    df_feat["charges_ratio"] = (df_feat["TotalCharges"] / (expected + 1e-9)).round(4)
    df_feat.loc[df_feat["tenure"] == 0, "charges_ratio"] = 1.0

    print(f"\n  파생 변수 1: tenure_group")
    print(df_feat["tenure_group"].value_counts().sort_index().to_string())

    cr = df_feat["charges_ratio"]
    print(f"\n  파생 변수 2: charges_ratio")
    print(f"  mean={cr.mean():.4f}, std={cr.std():.4f}, "
          f"min={cr.min():.4f}, max={cr.max():.4f}")

    # 분포 시각화
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    order = ["단기(0-12)", "중기(13-36)", "장기(37+)"]
    sns.countplot(data=df_feat, x="tenure_group", order=order,
                  hue="tenure_group", palette="Set2", legend=False, ax=axes[0])
    axes[0].set_title("파생 변수 1: tenure_group 분포")
    axes[0].set_xlabel("가입 기간 그룹")
    axes[0].set_ylabel("고객 수")
    for p in axes[0].patches:
        axes[0].annotate(f"{int(p.get_height())}",
                         (p.get_x() + p.get_width() / 2, p.get_height()),
                         ha="center", va="bottom", fontsize=9)

    df_feat["charges_ratio"].clip(0, 2).hist(bins=40, ax=axes[1],
                                              color="steelblue", edgecolor="white")
    axes[1].set_title("파생 변수 2: charges_ratio 분포 (0~2 clip)")
    axes[1].set_xlabel("charges_ratio")
    axes[1].set_ylabel("빈도")

    fig.suptitle("파생 변수 생성 — tenure_group / charges_ratio", fontsize=13)
    plt.tight_layout()
    _save("04_derived_features.png")

    # Churn과의 관계 시각화
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    tenure_churn = (df_feat.groupby(["tenure_group", TARGET_COLUMN], observed=True)
                    .size().unstack(fill_value=0))
    tenure_churn.plot(kind="bar", ax=axes[0], color=["steelblue", "coral"])
    axes[0].set_title("tenure_group × Churn 분포")
    axes[0].set_xlabel("가입 기간 그룹")
    axes[0].set_ylabel("고객 수")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="Churn")

    sns.boxplot(data=df_feat, x=TARGET_COLUMN, y="charges_ratio",
                hue=TARGET_COLUMN, palette={"No": "steelblue", "Yes": "coral"},
                legend=False, ax=axes[1])
    axes[1].set_ylim(0, 2)
    axes[1].set_title("charges_ratio × Churn 분포")
    axes[1].set_xlabel("Churn")
    axes[1].set_ylabel("charges_ratio")

    fig.suptitle("파생 변수와 Churn 관계", fontsize=13)
    plt.tight_layout()
    _save("04_derived_features_churn.png")

    return df_feat


# ──────────────────────────────────────────────────────────────────────────────
# sklearn Pipeline 객체 구현 
# ──────────────────────────────────────────────────────────────────────────────

def add_derived_features(df):
    """파생변수 생성 단계 (Pipeline 첫 스텝).

    - customerID 제거(식별자)
    - TotalCharges: 문자열 -> 숫자 변환
    - charges_ratio: 실제/예상 누적청구 비율 (tenure=0이면 1.0)
    - tenure_group: 가입 기간 구간화 (단기/중기/장기)
    """
    out = df.drop(columns=["customerID"]).copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")

    expected = out["tenure"] * out["MonthlyCharges"]
    out["charges_ratio"] = out["TotalCharges"] / (expected + 1e-9)
    out.loc[out["tenure"] == 0, "charges_ratio"] = 1.0

    out["tenure_group"] = pd.cut(
        out["tenure"], bins=[0, 12, 36, np.inf],
        labels=["단기", "중기", "장기"], include_lowest=True,
    ).astype(str)
    return out


def build_pipeline():
    """전처리 + 모델을 하나로 묶은 sklearn Pipeline 객체를 반환."""
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="mean")),   # TotalCharges 결측 평균 대체
        ("scale", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, make_column_selector(dtype_include=np.number)),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"),
         make_column_selector(dtype_include=object)),
    ])
    return Pipeline([
        ("derive", FunctionTransformer(add_derived_features)),
        ("preprocess", preprocessor),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced",
                                     random_state=RANDOM_STATE)),
    ])


def run_pipeline():
    """Pipeline 객체를 학습·평가해 구조와 성능을 출력."""
    df = load_data()
    y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    X = df.drop(columns=[TARGET_COLUMN])     # 원본 그대로 (전처리는 파이프라인이 담당)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    pipe = build_pipeline()
    pipe.fit(X_tr, y_tr) 

    print("=" * 60)
    print("[Pipeline 구조] (sklearn Pipeline 객체)")
    for name, step in pipe.named_steps.items():
        print(f"  - {name}: {type(step).__name__}")
    n_out = pipe.named_steps["preprocess"].get_feature_names_out().shape[0]
    print(f"  전처리 후 변수 수: {n_out}개")

    pred = pipe.predict(X_te)
    proba = pipe.predict_proba(X_te)[:, 1]
    print("  성능: " +
          f"Accuracy={accuracy_score(y_te, pred):.4f}, "
          f"Precision={precision_score(y_te, pred):.4f}, "
          f"Recall={recall_score(y_te, pred):.4f}, "
          f"F1={f1_score(y_te, pred):.4f}, "
          f"ROC-AUC={roc_auc_score(y_te, proba):.4f}")


def main():
    df_raw = load_data()
    df = prep(df_raw)

    # 전처리 기법별 비교 실험
    compare_imputation(df)       # 3-1. 결측치 처리 비교
    compare_encoding(df)         # 3-2. 범주형 인코딩 비교
    compare_scaling(df)          # 3-3. 스케일링 비교
    create_derived_features(df)  # 3-4. 파생 변수 생성

    # 위 기법을 엮은 Pipeline 객체 구현
    run_pipeline()

    print("=" * 60)
    print(f"STEP 03 완료. 이미지 저장 위치: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
