# Telco 고객 이탈 데이터 로드·기본 구조 확인 모듈 (STEP 01)
"""STEP 01 - 데이터 준비.

공개 데이터셋(Telco Customer Churn)을 로드해 기본 구조를 확인하고,
타겟 변수를 정의하며 제출용 정보(데이터셋 소개, 컬럼 설명 표, shape)를 출력한다.
"""

import pandas as pd

# 데이터 파일 경로
DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# 타겟 변수
TARGET_COLUMN = "Churn"

# 데이터셋 소개 (PDF 제출용)
DATASET_INTRO = (
    "Telco Customer Churn - 통신사 고객 이탈 예측용 공개 데이터셋. "
    "출처: Kaggle (blastchar/telco-customer-churn). "
    "각 행은 한 명의 고객이며, 가입 정보·서비스 이용·청구 정보와 "
    "이탈 여부(Churn)를 포함한다. 지도학습(이진 분류) 문제."
)

# 컬럼 설명 표 (PDF 제출용)
COLUMN_DESCRIPTIONS = {
    "customerID": "고객 고유 식별자",
    "gender": "성별 (Male/Female)",
    "SeniorCitizen": "고령자 여부 (0/1)",
    "Partner": "배우자 유무 (Yes/No)",
    "Dependents": "부양가족 유무 (Yes/No)",
    "tenure": "가입 유지 개월 수",
    "PhoneService": "전화 서비스 가입 여부",
    "MultipleLines": "복수 회선 사용 여부",
    "InternetService": "인터넷 서비스 종류 (DSL/Fiber optic/No)",
    "OnlineSecurity": "온라인 보안 서비스 가입 여부",
    "OnlineBackup": "온라인 백업 서비스 가입 여부",
    "DeviceProtection": "기기 보호 서비스 가입 여부",
    "TechSupport": "기술 지원 서비스 가입 여부",
    "StreamingTV": "스트리밍 TV 가입 여부",
    "StreamingMovies": "스트리밍 영화 가입 여부",
    "Contract": "계약 형태 (Month-to-month/One year/Two year)",
    "PaperlessBilling": "전자 청구서 사용 여부",
    "PaymentMethod": "결제 수단",
    "MonthlyCharges": "월 청구 금액",
    "TotalCharges": "누적 청구 금액",
    "Churn": "이탈 여부 (타겟, Yes/No)",
}


def load_data(path=DATA_PATH):
    """CSV를 읽어 DataFrame을 반환한다."""
    return pd.read_csv(path)


def describe_columns():
    """컬럼 설명 표를 DataFrame으로 반환한다 (출력/PDF용)."""
    return pd.DataFrame(
        {"컬럼": list(COLUMN_DESCRIPTIONS.keys()),
         "설명": list(COLUMN_DESCRIPTIONS.values())}
    )


def main():
    """STEP 01 결과를 콘솔에 출력한다."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)

    df = load_data()

    print("=" * 60)
    print("[1] 데이터셋 소개")
    print(DATASET_INTRO)

    print("=" * 60)
    print("[2] 데이터 shape")
    print(f"{df.shape}  (행 {df.shape[0]}개, 열 {df.shape[1]}개)")

    print("=" * 60)
    print("[3] 데이터 미리보기 (head)")
    print(df.head())

    print("=" * 60)
    print("[4] 데이터 구조 (info)")
    df.info()

    print("=" * 60)
    print("[5] 컬럼 설명 표")
    print(describe_columns().to_string(index=False))

    print("=" * 60)
    print("[6] 타겟 변수 정의")
    print(f"- 타겟: {TARGET_COLUMN} (고객 이탈 여부, Yes/No -> 이진 분류)")

    print("=" * 60)
    print("[7] 필수 조건 확인")
    numeric = df.select_dtypes(include="number").columns.tolist()
    categorical = df.select_dtypes(exclude="number").columns.tolist()
    print(f"- 샘플 수: {len(df)}개 (>= 500 충족)")
    print(f"- 수치형 변수 {len(numeric)}개: {numeric}")
    print(f"- 범주형 변수 {len(categorical)}개 포함 -> 수치형+범주형 혼합 충족")


if __name__ == "__main__":
    main()
