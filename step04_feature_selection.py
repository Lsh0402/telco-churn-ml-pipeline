
"""STEP 04 - Feature Selection.

Random Forest Feature Importance(Embedded 방식)로 변수 중요도를 산출한다.
모델 내장 방식이라 변수 간 상호작용·비선형 관계까지 반영하며,
인코딩된 수치형+범주형 혼합 데이터에 가장 적합.

  1. 전체 변수로 Random Forest 학습 -> 중요도 상위 N개 선정
  2. '전체 변수 vs 상위 N개' 제거 전/후 성능(Accuracy / F1 / ROC-AUC) 비교
  3. SHAP 요약 플롯으로 변수 기여도 설명 (Feature Importance 고도화)

그래프는 output/step04/ 에 저장된다.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from step01_data_prep import load_data, TARGET_COLUMN
from step03_feature_engineering import add_derived_features

OUTPUT_DIR = os.path.join("output", "step04")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 중요도 상위로 선정할 변수 개수
TOP_N = 15
# 재현성을 위한 고정 시드
RANDOM_STATE = 42


def _save(name):
    """현재 figure를 OUTPUT_DIR에 저장."""
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {path}")


def build_feature_matrix():
    """전처리 + 파생변수 + One-Hot 인코딩을 거친 (X, y)를 반환.

    파생변수 생성은 STEP 03의 add_derived_features를 재사용한다(중복 제거).
    이후 TotalCharges 결측을 평균(Mean) 대체하고 범주형을 One-Hot 인코딩한다.
    """
    df = load_data()
    # STEP 03 재사용: customerID 제거 + TotalCharges 숫자화 + tenure_group, charges_ratio 생성
    df = add_derived_features(df)
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())

    y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    features = df.drop(columns=[TARGET_COLUMN])

    cat_cols = features.select_dtypes(exclude=["number"]).columns.tolist()
    X = pd.get_dummies(features, columns=cat_cols, drop_first=True)

    bool_cols = X.select_dtypes("bool").columns
    X[bool_cols] = X[bool_cols].astype(int)
    return X, y


def evaluate(X_tr, X_te, y_tr, y_te):
    """RandomForest로 학습 후 성능 지표를 dict로 반환.

    클래스 불균형(약 3:1)을 고려해 class_weight='balanced' 사용.
    선정 변수 집합만 바꿔 동일 모델로 평가하므로 제거 전/후 비교가 공정.
    """
    clf = RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE,
        class_weight="balanced", n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    proba = clf.predict_proba(X_te)[:, 1]
    return {
        "n_features": X_tr.shape[1],
        "Accuracy": accuracy_score(y_te, pred),
        "F1": f1_score(y_te, pred),
        "ROC-AUC": roc_auc_score(y_te, proba),
    }


def rf_importance_ranking(X_tr, y_tr):
    """Random Forest Feature Importance 내림차순 Series를 반환."""
    clf = RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE,
        class_weight="balanced", n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)
    return pd.Series(clf.feature_importances_, index=X_tr.columns).sort_values(ascending=False)


def plot_importance(ranking):
    """중요도 상위 TOP_N개 변수를 가로 막대로 시각화."""
    top = ranking.head(TOP_N)[::-1]  # 가로 막대는 아래->위 순이라 뒤집음
    _, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top.index, top.values, color="steelblue")
    for i, v in enumerate(top.values):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax.set_title(f"Random Forest 변수 중요도 상위 {TOP_N}개")
    ax.set_xlabel("중요도(importance)")
    plt.tight_layout()
    _save("01_rf_importance.png")


def plot_performance(results):
    """제거 전/후 성능 비교 — 설정별 그룹 막대 (Accuracy / F1 / ROC-AUC)."""
    metrics = ["Accuracy", "F1", "ROC-AUC"]
    settings = list(results.keys())
    colors = ["gray", "coral"]

    x = range(len(metrics))
    width = 0.35
    _, ax = plt.subplots(figsize=(8, 5))
    for i, name in enumerate(settings):
        vals = [results[name][m] for m in metrics]
        bars = ax.bar([p + i * width for p in x], vals, width,
                      label=f"{name} ({results[name]['n_features']}개)", color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("점수")
    ax.set_title(f"변수 선택 전/후 성능 비교 (전체 vs 상위 {TOP_N}개)")
    ax.legend()
    plt.tight_layout()
    _save("02_performance_comparison.png")


def plot_shap_summary(X_tr, X_te, y_tr):
    """SHAP 요약 플롯 — 변수별 이탈 예측 기여도 (중요도 고도화).

    RF 모델을 TreeExplainer로 분석해, 각 변수가 이탈(양성) 예측을 얼마나
    밀고/당기는지 SHAP 값으로 보여준다. 단순 중요도 막대보다 방향성까지 드러난다.
    속도를 위해 평가셋 일부(최대 300건)만 사용한다.
    """
    print("=" * 60)
    print("[SHAP 요약 분석]")
    rf = RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE,
        class_weight="balanced", n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)

    sample = X_te.sample(min(300, len(X_te)), random_state=RANDOM_STATE)
    shap_values = shap.TreeExplainer(rf).shap_values(sample)
    # 이진분류 양성(이탈) 클래스의 기여도만 추출
    if isinstance(shap_values, list):
        sv_pos = shap_values[1]
    elif getattr(shap_values, "ndim", 2) == 3:
        sv_pos = shap_values[:, :, 1]
    else:
        sv_pos = shap_values

    shap.summary_plot(sv_pos, sample, max_display=TOP_N, show=False)
    plt.title(f"SHAP 요약 — 이탈 예측 기여도 상위 {TOP_N}개")
    plt.tight_layout()
    _save("03_shap_summary.png")


def main():
    X, y = build_feature_matrix()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    print("=" * 60)
    print(f"전체 변수 수: {X.shape[1]}개, 학습/평가 분할: {len(X_tr)} / {len(X_te)}")
    print(f"선정 기준: Random Forest 중요도 상위 {TOP_N}개")

    # 변수 중요도 산출 및 상위 N개 선정
    print("=" * 60)
    print(f"[Random Forest Feature Importance 상위 {TOP_N}개]")
    ranking = rf_importance_ranking(X_tr, y_tr)
    top_features = ranking.head(TOP_N).index.tolist()
    print(ranking.head(TOP_N).round(4).to_string())
    plot_importance(ranking)

    # 제거 전(전체) / 후(상위 N개) 성능 비교
    baseline = evaluate(X_tr, X_te, y_tr, y_te)
    selected = evaluate(X_tr[top_features], X_te[top_features], y_tr, y_te)

    results = {"전체": baseline, "상위 N개": selected}
    print("=" * 60)
    print("[제거 전/후 성능 비교]")
    print(f"  {'설정':<10}{'변수수':>6}{'Accuracy':>10}{'F1':>8}{'ROC-AUC':>10}")
    for name, r in results.items():
        print(f"  {name:<10}{r['n_features']:>6}{r['Accuracy']:>10.4f}"
              f"{r['F1']:>8.4f}{r['ROC-AUC']:>10.4f}")

    plot_performance(results)

    # SHAP 요약 분석 (Feature Importance 고도화)
    plot_shap_summary(X_tr, X_te, y_tr)

    print("=" * 60)
    print(f"STEP 04 완료. 이미지 저장 위치: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
