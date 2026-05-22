# Telco Customer Churn ML Pipeline

통신사 고객 이탈(Churn) 예측을 위한 머신러닝 특성 공학(Feature Engineering) 파이프라인 구현 과제.

## 개요

실제 공개 데이터셋(Telco Customer Churn)을 활용해 EDA → 결측치 처리 → 인코딩 → 스케일링 → 변수 선택 → 모델 학습·평가까지 전체 ML 파이프라인을 구현하고, 전처리·변수 선택 전략에 따른 성능 차이를 비교·분석한다.

## 데이터셋

- **이름**: Telco Customer Churn
- **출처**: [Kaggle](https://www.kaggle.com/blastchar/telco-customer-churn)
- **파일**: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **규모**: 7,043행 × 21열
- **타겟**: `Churn` (고객 이탈 여부, 이진 분류)

## 진행 단계

| STEP | 내용 |
|------|------|
| 01 | 데이터 준비 |
| 02 | 탐색적 데이터 분석 (EDA) |
| 03 | 특성 공학 파이프라인 (결측치/인코딩/스케일링/파생변수) |
| 04 | 변수 선택 (Feature Selection) |
| 05 | 모델 학습 및 평가 |
| 06 | 실험 비교 (Base / Exp-1 / Exp-2 / Exp-3) |
| 07 | 최종 결론 |

## 사용 라이브러리

`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `lightgbm`, `shap`
