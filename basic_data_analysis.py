"""
데이터 분석 기초 Python 코드 모음
유형별로 그룹화되어 있음
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# 1. 데이터 불러오기 / 저장 (Load & Save)
# =========================================================
def load_and_save_examples():
    # CSV
    df = pd.read_csv("data.csv")
    df.to_csv("out.csv", index=False, encoding="utf-8-sig")

    # Excel
    df = pd.read_excel("data.xlsx", sheet_name="Sheet1")
    df.to_excel("out.xlsx", index=False)

    # JSON / Parquet
    df = pd.read_json("data.json")
    df = pd.read_parquet("data.parquet")

    # 옵션 예시
    df = pd.read_csv("data.csv", sep=",", header=0, na_values=["NA", "?"])
    return df


# =========================================================
# 2. 데이터 탐색 (EDA - 기본 확인)
# =========================================================
def explore(df):
    print(df.shape)          # (행, 열)
    print(df.head())         # 앞 5행
    print(df.tail())         # 뒤 5행
    print(df.info())         # 타입, 결측치 확인
    print(df.describe())     # 수치형 통계 요약
    print(df.describe(include="object"))  # 범주형 요약
    print(df.columns.tolist())
    print(df.dtypes)
    print(df.nunique())
    print(df["col"].value_counts())


# =========================================================
# 3. 결측치 / 중복 처리 (Missing & Duplicates)
# =========================================================
def handle_missing_and_duplicates(df):
    # 결측치 확인
    print(df.isnull().sum())
    print(df.isnull().mean() * 100)

    # 결측치 처리
    df = df.dropna()                          # 제거
    df = df.dropna(subset=["col"])            # 특정 열만
    df["col"] = df["col"].fillna(0)           # 상수로 채우기
    df["col"] = df["col"].fillna(df["col"].mean())   # 평균
    df["col"] = df["col"].fillna(df["col"].median()) # 중앙값
    df["col"] = df["col"].fillna(method="ffill")     # 앞값

    # 중복 처리
    print(df.duplicated().sum())
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["id"], keep="last")
    return df


# =========================================================
# 4. 선택 / 필터링 / 정렬 (Selection & Filtering)
# =========================================================
def select_filter_sort(df):
    # 열 선택
    df["col"]
    df[["col1", "col2"]]

    # 행 선택
    df.iloc[0:5]                        # 위치 기반
    df.loc[df["age"] > 20]              # 라벨 / 조건 기반

    # 조건 필터링
    df[(df["age"] > 20) & (df["city"] == "Seoul")]
    df[df["name"].str.contains("kim", case=False, na=False)]
    df[df["col"].isin([1, 2, 3])]
    df.query("age > 20 and city == 'Seoul'")

    # 정렬
    df.sort_values(by="age", ascending=False)
    df.sort_values(by=["city", "age"], ascending=[True, False])
    df.sort_index()


# =========================================================
# 5. 데이터 변환 / 파생 변수 (Transform & Feature)
# =========================================================
def transform(df):
    # 열 이름 변경
    df = df.rename(columns={"old": "new"})

    # 타입 변환
    df["col"] = df["col"].astype(float)
    df["date"] = pd.to_datetime(df["date"])

    # 새 열 생성
    df["age_group"] = pd.cut(df["age"], bins=[0, 20, 40, 60, 100],
                             labels=["child", "young", "mid", "old"])
    df["log_income"] = np.log1p(df["income"])
    df["is_adult"] = (df["age"] >= 18).astype(int)

    # apply / map
    df["name_len"] = df["name"].apply(len)
    df["grade"] = df["score"].map({1: "A", 2: "B", 3: "C"})

    # 문자열 처리
    df["name"] = df["name"].str.strip().str.lower()
    df[["first", "last"]] = df["name"].str.split(" ", expand=True)
    return df


# =========================================================
# 6. 그룹화 / 집계 (GroupBy & Aggregation)
# =========================================================
def groupby_examples(df):
    df.groupby("city")["sales"].mean()
    df.groupby("city")["sales"].agg(["mean", "sum", "count", "std"])
    df.groupby(["city", "gender"]).agg(
        avg_sales=("sales", "mean"),
        total_sales=("sales", "sum"),
        n=("id", "count"),
    ).reset_index()

    # 피벗 테이블
    pd.pivot_table(df, index="city", columns="gender",
                   values="sales", aggfunc="mean")

    # 크로스탭
    pd.crosstab(df["city"], df["gender"])


# =========================================================
# 7. 병합 / 결합 (Merge, Join, Concat)
# =========================================================
def combine(df1, df2):
    pd.merge(df1, df2, on="id", how="inner")
    pd.merge(df1, df2, on="id", how="left")
    pd.merge(df1, df2, left_on="uid", right_on="id", how="outer")

    pd.concat([df1, df2], axis=0, ignore_index=True)  # 행 방향
    pd.concat([df1, df2], axis=1)                     # 열 방향


# =========================================================
# 8. 시계열 처리 (Datetime & Time Series)
# =========================================================
def datetime_examples(df):
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.day_name()

    df = df.set_index("date")
    df.resample("M")["sales"].sum()       # 월별 합계
    df.resample("W")["sales"].mean()      # 주별 평균
    df["rolling7"] = df["sales"].rolling(window=7).mean()
    df["diff"] = df["sales"].diff()
    df["pct"] = df["sales"].pct_change()


# =========================================================
# 9. 통계 / 상관관계 (Statistics & Correlation)
# =========================================================
def statistics(df):
    df.mean(numeric_only=True)
    df.median(numeric_only=True)
    df.std(numeric_only=True)
    df.var(numeric_only=True)
    df.quantile([0.25, 0.5, 0.75])
    df.corr(numeric_only=True)
    df.cov(numeric_only=True)
    df["col"].skew()
    df["col"].kurt()


# =========================================================
# 10. 시각화 (Visualization)
# =========================================================
def visualize(df):
    # matplotlib
    plt.figure(figsize=(8, 5))
    plt.plot(df["date"], df["sales"])
    plt.title("Sales Trend")
    plt.xlabel("Date"); plt.ylabel("Sales")
    plt.grid(True); plt.tight_layout(); plt.show()

    # pandas 내장
    df["sales"].hist(bins=30)
    df.plot(kind="scatter", x="age", y="income")
    df["city"].value_counts().plot(kind="bar")
    df.boxplot(column="sales", by="city")

    # seaborn
    sns.histplot(df["sales"], kde=True)
    sns.boxplot(x="city", y="sales", data=df)
    sns.scatterplot(x="age", y="income", hue="gender", data=df)
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
    sns.pairplot(df[["age", "income", "sales"]])


# =========================================================
# 11. 이상치 탐지 (Outlier Detection)
# =========================================================
def detect_outliers(df, col="sales"):
    # IQR 방식
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]

    # Z-score 방식
    z = (df[col] - df[col].mean()) / df[col].std()
    outliers_z = df[np.abs(z) > 3]
    return outliers, outliers_z


# =========================================================
# 12. 스케일링 / 인코딩 (Preprocessing)
# =========================================================
def preprocessing(df):
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder

    # 표준화 / 정규화
    scaler = StandardScaler()
    df[["age", "income"]] = scaler.fit_transform(df[["age", "income"]])

    mm = MinMaxScaler()
    df[["age", "income"]] = mm.fit_transform(df[["age", "income"]])

    # 라벨 인코딩
    le = LabelEncoder()
    df["gender_enc"] = le.fit_transform(df["gender"])

    # 원-핫 인코딩
    df = pd.get_dummies(df, columns=["city"], drop_first=True)
    return df


if __name__ == "__main__":
    print("데이터 분석 기초 코드 모음 - 각 함수를 참고해서 사용하세요.")
