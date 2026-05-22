# Telco 고객 이탈 탐색적 데이터 분석 모듈 (STEP 02)
"""STEP 02 - EDA.

결측치 분석, 이상치 탐색, 변수 분포 시각화, 상관관계 분석, 타겟 분포 확인.
그래프는 output/step02/ 에 저장된다.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from step01_data_prep import load_data, TARGET_COLUMN

OUTPUT_DIR = os.path.join("output", "step02")
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _save(name):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {path}")


def prep(df):
    """EDA용 최소 전처리."""
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out = out.drop(columns=["customerID"])
    out["Churn_num"] = out[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    return out


NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
KEY_CAT_COLS = ["Contract", "InternetService", "PaymentMethod",
                "gender", "Partner", "PaperlessBilling"]


def analyze_missing(df):
    print("=" * 60)
    print("[1] 결측치 비율 분석")
    miss = df.isnull().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    table = pd.DataFrame({"결측 수": miss, "결측률(%)": miss_pct})
    with_missing = table[table["결측 수"] > 0]
    print(with_missing.to_string() if not with_missing.empty else "  결측치 없음 (0건)")

    fig, ax = plt.subplots(figsize=(6, 3))
    if with_missing.empty:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=12)
        ax.axis("off")
    else:
        with_missing["결측률(%)"].plot(kind="bar", ax=ax, color="coral")
        ax.set_title("결측치 비율")
        ax.set_ylabel("결측률 (%)")
    plt.tight_layout()
    _save("01_missing_values.png")


def analyze_histogram(df):
    print("=" * 60)
    print("[2] 수치형 변수 분포 (Histogram)")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        df[col].dropna().hist(bins=30, ax=ax, color="steelblue", edgecolor="white")
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("빈도")
        print(f"  {col}: mean={df[col].mean():.2f}, std={df[col].std():.2f}, "
              f"min={df[col].min():.2f}, max={df[col].max():.2f}")
    plt.suptitle("수치형 변수 분포 (Histogram)", fontsize=13)
    plt.tight_layout()
    _save("02_histogram.png")


def analyze_boxplot(df):
    print("=" * 60)
    print("[3] 이상치 탐색 (Boxplot + IQR)")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.boxplot(data=df, x=TARGET_COLUMN, y=col, ax=ax,
                    order=["No", "Yes"], hue=TARGET_COLUMN,
                    palette={"No": "steelblue", "Yes": "coral"}, legend=False)
        ax.set_title(f"{col} by Churn")
    plt.suptitle("수치형 변수 Boxplot (Churn별)", fontsize=13)
    plt.tight_layout()
    _save("03_boxplot.png")

    for col in NUMERIC_COLS:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        out_cnt = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        print(f"  {col}: IQR=[{q1 - 1.5*iqr:.2f}, {q3 + 1.5*iqr:.2f}], 이상치 {out_cnt}건")


def analyze_heatmap(df):
    print("=" * 60)
    print("[4] 상관관계 분석 (Heatmap)")
    corr_cols = NUMERIC_COLS + ["SeniorCitizen", "Churn_num"]
    corr = df[corr_cols].corr()
    print(corr.round(3).to_string())

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=ax, square=True, linewidths=0.5)
    ax.set_title("상관관계 Heatmap")
    plt.tight_layout()
    _save("04_heatmap.png")


def analyze_target(df):
    print("=" * 60)
    print("[5] 타겟 변수 분포 (Churn)")
    counts = df[TARGET_COLUMN].value_counts()
    ratio = df[TARGET_COLUMN].value_counts(normalize=True)
    print(f"  유지(No) : {counts['No']}건 ({ratio['No']:.1%})")
    print(f"  이탈(Yes): {counts['Yes']}건 ({ratio['Yes']:.1%})")


def analyze_categorical(df):
    print("=" * 60)
    print("[6] 주요 범주형 변수별 이탈률 (Barplot)")
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flatten(), KEY_CAT_COLS):
        rate = df.groupby(col)["Churn_num"].mean().sort_values(ascending=False)
        ax.bar(rate.index, rate.values, color="steelblue")
        ax.set_title(f"{col}별 이탈률")
        ax.set_ylabel("이탈률")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=25)
        for i, v in enumerate(rate.values):
            ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        print(f"  {col}: {dict(rate.round(3))}")
    plt.suptitle("주요 범주형 변수별 이탈률 (Barplot)", fontsize=13)
    plt.tight_layout()
    _save("05_barplot.png")


def print_summary(df):
    print("=" * 60)
    print("[7] 분석 결과 요약")
    counts = df[TARGET_COLUMN].value_counts()
    ratio = df[TARGET_COLUMN].value_counts(normalize=True)
    print()
    print("▶ 데이터 품질 문제")
    print("  - TotalCharges: 원본 object 타입, 공백값 11건 -> NaN (전처리 필요)")
    print("  - SeniorCitizen: 의미상 범주형이나 int(0/1)로 저장됨")
    print("  - 나머지 19개 컬럼 결측치 없음")
    print()
    print("▶ 클래스 불균형 여부")
    print(f"  - 유지(No): {counts['No']}건 ({ratio['No']:.1%}), 이탈(Yes): {counts['Yes']}건 ({ratio['Yes']:.1%})")
    print("  - 불균형 존재 (약 3:1). ROC-AUC / F1-score 기준 사용 권장")
    print()
    print("▶ 주요 변수 특징")
    print("  - tenure: 장기 고객일수록 이탈률 낮음 (Boxplot 참고)")
    print("  - MonthlyCharges: 이탈 고객이 유지 고객보다 높은 경향")
    print("  - Contract: Month-to-month 고객 이탈률 가장 높음")
    print("  - InternetService: Fiber optic 고객 이탈률 높음")
    print("  - TotalCharges-tenure 상관 높음 (Heatmap 참고, 다중공선성 주의)")


def main():
    df_raw = load_data()
    df = prep(df_raw)

    analyze_missing(df)
    analyze_histogram(df)
    analyze_boxplot(df)
    analyze_heatmap(df)
    analyze_target(df)
    analyze_categorical(df)
    print_summary(df)

    print("=" * 60)
    print(f"STEP 02 완료. 이미지 저장 위치: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
