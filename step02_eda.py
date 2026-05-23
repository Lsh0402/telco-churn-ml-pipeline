
"""STEP 02 - EDA.

분석 5가지를 순서대로 수행하고, 각 분석에 가장 적합한 시각화를 적용.
  1. 결측치 비율 분석   -> Heatmap
  2. 이상치 탐색        -> Boxplot
  3. 변수 분포 시각화   -> Histogram
  4. 상관관계 분석      -> Heatmap
  5. 타겟 변수 분포 확인 -> Countplot
마지막으로 분석 결과(데이터 품질 문제 / 불균형 여부 / 주요 변수 특징)를 정리.
그래프는 output/step02/ 에 저장.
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

# Windows 한글 폰트 설정, 마이너스 기호 깨짐 방지
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 연속형으로 다룰 수치형 컬럼 (SeniorCitizen은 0/1이라 의미상 범주형 -> 제외)
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def _save(name):
    """현재 figure를 OUTPUT_DIR에 저장하고 닫는다."""
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {path}")


def prep(df):
    """EDA용 최소 전처리.

    - TotalCharges: 원본이 object(문자열)라 숫자로 변환. 공백 11건은 NaN 처리.
    - customerID: 식별자라 분석 대상 아님 -> 제거.
    - Churn_num: 상관관계 계산용 수치형 타겟 (Yes->1, No->0).
    """
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out = out.drop(columns=["customerID"])
    out["Churn_num"] = out[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    return out


def analyze_missing(df):
    """[1] 결측치 비율 분석 -> Heatmap.

    모든 컬럼의 결측률(%)을 1xN 행렬로 만들어 Heatmap으로 표시한다.
    결측 없는 컬럼은 0(밝은 색)으로 나와 어느 컬럼이 깨끗한지 한눈에 보인다.
    """
    print("=" * 60)
    print("[1] 결측치 비율 분석")
    miss = df.isnull().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    table = pd.DataFrame({"결측 수": miss, "결측률(%)": miss_pct})
    with_missing = table[table["결측 수"] > 0]
    print(with_missing.to_string() if not with_missing.empty else "  결측치 없음 (0건)")

    matrix = miss_pct.values.reshape(1, -1)  
    _, ax = plt.subplots(figsize=(14, 2))
    sns.heatmap(matrix, xticklabels=miss_pct.index, yticklabels=["결측률(%)"],
                annot=True, fmt=".2f", cmap="Reds", linewidths=0.5,
                vmin=0, vmax=max(miss_pct.max(), 1), ax=ax)
    ax.set_title("결측치 비율 분석 — 컬럼별 결측률 Heatmap (%)")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    _save("01_missing_heatmap.png")


def analyze_outliers(df):
    """[2] 이상치 탐색 -> Boxplot.

    수치형 변수별 Boxplot으로 사분위 범위 밖 이상치를 시각적으로 확인하고,
    IQR(Q1-1.5*IQR ~ Q3+1.5*IQR) 기준 이상치 개수를 수치로 출력한다.
    """
    print("=" * 60)
    print("[2] 이상치 탐색 (Boxplot + IQR)")
    _, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.boxplot(y=df[col], ax=ax, color="steelblue")
        ax.set_title(col)
    plt.suptitle("이상치 탐색 — 수치형 변수 Boxplot", fontsize=13)
    plt.tight_layout()
    _save("02_outlier_boxplot.png")

    for col in NUMERIC_COLS:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        out_cnt = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        print(f"  {col}: IQR=[{q1 - 1.5*iqr:.2f}, {q3 + 1.5*iqr:.2f}], 이상치 {out_cnt}건")


def analyze_distribution(df):
    """[3] 변수 분포 시각화 -> Histogram.

    수치형 변수의 분포를 히스토그램으로 확인하고 기초 통계량을 출력한다.
    """
    print("=" * 60)
    print("[3] 변수 분포 시각화 (Histogram)")
    _, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        df[col].dropna().hist(bins=30, ax=ax, color="steelblue", edgecolor="white")
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("빈도")
        print(f"  {col}: mean={df[col].mean():.2f}, std={df[col].std():.2f}, "
              f"min={df[col].min():.2f}, max={df[col].max():.2f}")
    plt.suptitle("변수 분포 시각화 — 수치형 변수 Histogram", fontsize=13)
    plt.tight_layout()
    _save("03_distribution_histogram.png")


def analyze_correlation(df):
    """[4] 상관관계 분석 -> Heatmap.

    수치형 변수 + SeniorCitizen(0/1) + Churn_num(0/1) 간 피어슨 상관계수를
    히트맵으로 표시한다. Churn_num과의 상관도로 이탈 관련 변수를 파악한다.
    """
    print("=" * 60)
    print("[4] 상관관계 분석 (Heatmap)")
    corr_cols = NUMERIC_COLS + ["SeniorCitizen", "Churn_num"]
    corr = df[corr_cols].corr()
    print(corr.round(3).to_string())

    _, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=ax, square=True, linewidths=0.5)
    ax.set_title("상관관계 분석 — 상관계수 Heatmap")
    plt.tight_layout()
    _save("04_correlation_heatmap.png")


def analyze_target(df):
    """[5] 타겟 변수 분포 확인 -> Countplot.

    Churn(이탈 여부) 클래스별 고객 수를 Countplot으로 표시하고,
    건수와 비율을 출력해 클래스 불균형을 확인한다.
    """
    print("=" * 60)
    print("[5] 타겟 변수 분포 확인 (Countplot)")
    counts = df[TARGET_COLUMN].value_counts()
    ratio = df[TARGET_COLUMN].value_counts(normalize=True)
    print(f"  유지(No) : {counts['No']}건 ({ratio['No']:.1%})")
    print(f"  이탈(Yes): {counts['Yes']}건 ({ratio['Yes']:.1%})")

    _, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=df, x=TARGET_COLUMN, order=["No", "Yes"],
                  hue=TARGET_COLUMN, palette={"No": "steelblue", "Yes": "coral"},
                  legend=False, ax=ax)
    ax.set_title("타겟 변수 분포 — Churn Countplot")
    ax.set_xlabel("Churn")
    ax.set_ylabel("고객 수")
    # 막대 위에 건수 표기
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}",
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    _save("05_target_countplot.png")


def print_summary(df):
    """[6] 분석 결과 작성 — 데이터 품질 문제 / 불균형 여부 / 주요 변수 특징."""
    print("=" * 60)
    print("[6] 분석 결과 작성")
    counts = df[TARGET_COLUMN].value_counts()
    ratio = df[TARGET_COLUMN].value_counts(normalize=True)
    print()
    print("▶ 데이터 품질 문제")
    print("  - TotalCharges: 원본 object 타입, 공백값 11건 -> NaN (전처리 필요)")
    print("  - SeniorCitizen: 의미상 범주형이나 int(0/1)로 저장됨")
    print("  - 나머지 19개 컬럼 결측치 없음")
    print()
    print("▶ 불균형 여부")
    print(f"  - 유지(No): {counts['No']}건 ({ratio['No']:.1%}), 이탈(Yes): {counts['Yes']}건 ({ratio['Yes']:.1%})")
    print("  - 클래스 불균형 존재 (약 3:1). ROC-AUC / F1-score 기준 사용 권장")
    print()
    print("▶ 주요 변수 특징")
    print("  - tenure: Churn_num과 음의 상관(-0.35) -> 장기 고객일수록 이탈 적음")
    print("  - MonthlyCharges: Churn_num과 양의 상관(+0.19) -> 월 청구액 높을수록 이탈 경향")
    print("  - TotalCharges: tenure와 강한 양의 상관(0.83) -> 다중공선성 주의")
    print("  - SeniorCitizen: Churn_num과 양의 상관(+0.15) -> 고령자 이탈 다소 높음")


def main():
    df_raw = load_data()
    df = prep(df_raw)

    analyze_missing(df)       # 1. 결측치 비율 분석 -> Heatmap
    analyze_outliers(df)      # 2. 이상치 탐색       -> Boxplot
    analyze_distribution(df)  # 3. 변수 분포 시각화  -> Histogram
    analyze_correlation(df)   # 4. 상관관계 분석     -> Heatmap
    analyze_target(df)        # 5. 타겟 변수 분포    -> Countplot
    print_summary(df)         # 6. 분석 결과 작성

    print("=" * 60)
    print(f"STEP 02 완료. 이미지 저장 위치: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
