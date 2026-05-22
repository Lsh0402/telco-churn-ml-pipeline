# Telco 고객 이탈 탐색적 데이터 분석 모듈 (STEP 02)
"""STEP 02 - EDA.

결측치 분석, 이상치 탐색, 변수 분포 시각화, 상관관계 분석, 타겟 분포 확인.
그래프는 output/step02/ 에 저장된다.
"""

import os
import matplotlib
matplotlib.use("Agg")  # 화면 출력 없이 파일로 저장하는 백엔드 설정 (서버/스크립트 환경용)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from step01_data_prep import load_data, TARGET_COLUMN

# 그래프 저장 경로 — 없으면 자동 생성
OUTPUT_DIR = os.path.join("output", "step02")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Windows 한글 폰트 설정 (Malgun Gothic), 마이너스 기호 깨짐 방지
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def _save(name):
    """현재 figure를 OUTPUT_DIR에 저장하고 닫는다."""
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {path}")


def prep(df):
    """EDA용 최소 전처리.

    - TotalCharges: 원본이 object(문자열)라 숫자로 변환 필요.
      공백 문자열("")이 11건 있어 to_numeric의 errors='coerce'로 NaN 처리.
    - customerID: 고객 식별자라 분석 대상 아님 → 제거.
    - Churn_num: 상관관계 계산용 수치형 타겟 (Yes→1, No→0).
    """
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out = out.drop(columns=["customerID"])
    out["Churn_num"] = out[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    return out


# EDA에서 수치형으로 다룰 컬럼 (SeniorCitizen은 의미상 범주형이라 제외)
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# 이탈률 비교에 의미 있는 범주형 컬럼 6개 선정
KEY_CAT_COLS = ["Contract", "InternetService", "PaymentMethod",
                "gender", "Partner", "PaperlessBilling"]


def analyze_missing(df):
    """[1] 결측치 비율 분석 (텍스트 출력만).

    시각화는 analyze_categorical()의 첫 번째 패널(05_barplot.png)에 포함된다.
    """
    print("=" * 60)
    print("[1] 결측치 비율 분석")
    miss = df.isnull().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    table = pd.DataFrame({"결측 수": miss, "결측률(%)": miss_pct})
    with_missing = table[table["결측 수"] > 0]  # 결측치 있는 컬럼만 표시
    print(with_missing.to_string() if not with_missing.empty else "  결측치 없음 (0건)")
    return miss_pct  # analyze_categorical에서 첫 패널로 사용


def analyze_histogram(df):
    """[2] 수치형 변수 분포 시각화 (Histogram).

    tenure(가입 기간), MonthlyCharges(월 청구액), TotalCharges(누적 청구액)의
    분포를 히스토그램으로 확인한다. 각 변수의 기초 통계량도 함께 출력.
    """
    print("=" * 60)
    print("[2] 수치형 변수 분포 (Histogram)")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        # dropna: TotalCharges의 NaN 11건 제외하고 그림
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
    """[3] 이상치 탐색 (Boxplot + IQR).

    Churn(이탈 여부)별로 수치형 변수의 분포를 비교한다.
    IQR(사분위 범위) 방식으로 이상치 개수도 수치로 출력한다.
    IQR 기준: Q1 - 1.5*IQR ~ Q3 + 1.5*IQR 범위를 벗어나면 이상치.
    """
    print("=" * 60)
    print("[3] 이상치 탐색 (Boxplot + IQR)")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, col in zip(axes, NUMERIC_COLS):
        # hue=TARGET_COLUMN: seaborn 0.13+ 에서 palette 사용 시 hue 필수
        sns.boxplot(data=df, x=TARGET_COLUMN, y=col, ax=ax,
                    order=["No", "Yes"], hue=TARGET_COLUMN,
                    palette={"No": "steelblue", "Yes": "coral"}, legend=False)
        ax.set_title(f"{col} by Churn")
    plt.suptitle("수치형 변수 Boxplot (Churn별)", fontsize=13)
    plt.tight_layout()
    _save("03_boxplot.png")

    # IQR 방식으로 이상치 수 계산
    for col in NUMERIC_COLS:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        out_cnt = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        print(f"  {col}: IQR=[{q1 - 1.5*iqr:.2f}, {q3 + 1.5*iqr:.2f}], 이상치 {out_cnt}건")


def analyze_heatmap(df):
    """[4] 상관관계 분석 (Heatmap).

    수치형 변수 + SeniorCitizen(0/1) + Churn_num(0/1) 간의 피어슨 상관계수를
    히트맵으로 시각화한다. 타겟(Churn_num)과의 상관도로 중요 변수를 파악한다.
    """
    print("=" * 60)
    print("[4] 상관관계 분석 (Heatmap)")
    # SeniorCitizen은 수치형(0/1)이라 상관계수 계산 가능 → 포함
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
    """[5] 타겟 변수 분포 확인 (Churn).

    이탈(Yes) / 유지(No) 건수와 비율을 출력한다.
    클래스 불균형(약 3:1) 여부를 파악하는 것이 목적.
    """
    print("=" * 60)
    print("[5] 타겟 변수 분포 (Churn)")
    counts = df[TARGET_COLUMN].value_counts()
    ratio = df[TARGET_COLUMN].value_counts(normalize=True)
    print(f"  유지(No) : {counts['No']}건 ({ratio['No']:.1%})")
    print(f"  이탈(Yes): {counts['Yes']}건 ({ratio['Yes']:.1%})")


def analyze_categorical(df, miss_pct):
    """[6] Barplot — 결측치 비율 + 주요 범주형 변수별 이탈률.

    첫 번째 패널: 컬럼별 결측치 비율 (miss_pct는 analyze_missing의 반환값).
    나머지 6개 패널: 범주형 변수별 평균 이탈률(Churn_num의 mean).
    이탈률이 높은 카테고리를 왼쪽에 정렬(sort_values)해 한눈에 비교 가능하게 한다.
    """
    print("=" * 60)
    print("[6] 주요 범주형 변수별 이탈률 (Barplot)")

    # 2행 4열(8칸) — 결측치 1 + 범주형 6 = 7개 패널 사용, 마지막 1칸 비움
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes_flat = axes.flatten()

    # 첫 번째 패널: 결측치 비율 barplot
    miss_plot = miss_pct[miss_pct > 0]
    if miss_plot.empty:
        axes_flat[0].text(0.5, 0.5, "결측치 없음", ha="center", va="center", fontsize=11)
        axes_flat[0].axis("off")
    else:
        axes_flat[0].bar(miss_plot.index, miss_plot.values, color="coral")
        axes_flat[0].tick_params(axis="x", rotation=25)
        for i, v in enumerate(miss_plot.values):
            axes_flat[0].text(i, v + 0.01, f"{v:.2f}%", ha="center", fontsize=8)
    axes_flat[0].set_title("결측치 비율 (%)")
    axes_flat[0].set_ylabel("결측률 (%)")

    # 나머지 패널: 범주형 변수별 이탈률
    for ax, col in zip(axes_flat[1:], KEY_CAT_COLS):
        # 카테고리별 이탈률 = Churn_num(0/1)의 평균
        rate = df.groupby(col)["Churn_num"].mean().sort_values(ascending=False)
        ax.bar(rate.index, rate.values, color="steelblue")
        ax.set_title(f"{col}별 이탈률")
        ax.set_ylabel("이탈률")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=25)
        # 막대 위에 수치 표기
        for i, v in enumerate(rate.values):
            ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        print(f"  {col}: {dict(rate.round(3))}")

    # 마지막 빈 칸 숨김
    axes_flat[-1].axis("off")

    plt.suptitle("Barplot — 결측치 비율 & 범주형 변수별 이탈률", fontsize=13)
    plt.tight_layout()
    _save("05_barplot.png")


def print_summary(df):
    """[7] EDA 결과 요약 출력 (PDF 분석 결과 작성용).

    데이터 품질 문제 / 클래스 불균형 여부 / 주요 변수 특징을 정리해 출력한다.
    """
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

    miss_pct = analyze_missing(df)
    analyze_histogram(df)
    analyze_boxplot(df)
    analyze_heatmap(df)
    analyze_target(df)
    analyze_categorical(df, miss_pct)
    print_summary(df)

    print("=" * 60)
    print(f"STEP 02 완료. 이미지 저장 위치: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
