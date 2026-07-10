

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)


df = pd.read_excel("emp-data.xlsx")

print("=" * 80)
print("STEP 0: RAW DATA")
print("=" * 80)
print(df.head())
print("\nShape:", df.shape)
print("\nInfo:")
print(df.info())

print("\n" + "=" * 80)
print("TASK 1: CATEGORICAL vs NUMERICAL ATTRIBUTES")
print("=" * 80)

categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()

id_cols = ["Employee_ID"]
categorical_cols = [c for c in categorical_cols if c not in id_cols]

print("Identifier column(s):", id_cols)
print("Categorical attributes:", categorical_cols)
print("Numerical attributes  :", numerical_cols)

print("\n" + "=" * 80)
print("TASK 2: LABEL ENCODING (Gender, Education)")
print("=" * 80)

df_encoded = df.copy()
label_encoders = {}

for col in ["Gender", "Education"]:
    le = LabelEncoder()
    df_encoded[col + "_LabelEnc"] = le.fit_transform(df_encoded[col])
    label_encoders[col] = le
    print(f"\n{col} mapping:")
    for cls, code in zip(le.classes_, le.transform(le.classes_)):
        print(f"  {cls} -> {code}")

print("\nSample after Label Encoding:")
print(df_encoded[["Gender", "Gender_LabelEnc", "Education", "Education_LabelEnc"]].head())


print("\n" + "=" * 80)
print("TASK 3: ONE HOT ENCODING (Department, City, Work_Mode, Job_Role)")
print("=" * 80) 

ohe_cols = ["Department", "City", "Work_Mode", "Job_Role"]


df_ohe = pd.get_dummies(df_encoded, columns=ohe_cols, prefix=ohe_cols)

print("\nNew one-hot columns created:")
new_ohe_columns = [c for c in df_ohe.columns if any(c.startswith(p + "_") for p in ohe_cols)]
print(new_ohe_columns)
print("\nSample after One Hot Encoding:")
print(df_ohe[new_ohe_columns].head())


ohe = OneHotEncoder(sparse_output=False, dtype=int)
ohe_array = ohe.fit_transform(df[ohe_cols])
ohe_sklearn_df = pd.DataFrame(ohe_array, columns=ohe.get_feature_names_out(ohe_cols))
print("\n(sklearn OneHotEncoder equivalent — first 5 rows)")
print(ohe_sklearn_df.head())


print("\n" + "=" * 80)
print("TASK 4: STANDARD SCALER (Age, Experience, Salary, Performance_Score)")
print("=" * 80)

scale_cols = ["Age", "Experience", "Salary", "Performance_Score"]

scaler_std = StandardScaler()
df_standard_scaled = df_ohe.copy()
df_standard_scaled[[c + "_Std" for c in scale_cols]] = scaler_std.fit_transform(df[scale_cols])

print("\nBefore scaling (describe):")
print(df[scale_cols].describe())

print("\nAfter StandardScaler (describe):")
print(df_standard_scaled[[c + "_Std" for c in scale_cols]].describe())

print("\nSample rows:")
print(df_standard_scaled[scale_cols + [c + "_Std" for c in scale_cols]].head())


print("\n" + "=" * 80)
print("TASK 5: MINMAX SCALER vs STANDARD SCALER")
print("=" * 80)

scaler_mm = MinMaxScaler()
df_minmax_scaled = df_standard_scaled.copy()
df_minmax_scaled[[c + "_MinMax" for c in scale_cols]] = scaler_mm.fit_transform(df[scale_cols])

print("\nAfter MinMaxScaler (describe):")
print(df_minmax_scaled[[c + "_MinMax" for c in scale_cols]].describe())

comparison_table = pd.concat(
    [
        df[scale_cols].add_suffix("_Raw"),
        df_standard_scaled[[c + "_Std" for c in scale_cols]],
        df_minmax_scaled[[c + "_MinMax" for c in scale_cols]],
    ],
    axis=1,
)
print("\nSide-by-side comparison (first 5 rows, Salary only shown for brevity):")
print(comparison_table[["Salary_Raw", "Salary_Std", "Salary_MinMax"]].head())

print(
    """
Comparison summary:
- StandardScaler centers data to mean=0, std=1. Values can be negative,
  and the range depends on the spread (outliers) of the original data.
- MinMaxScaler rescales data into a fixed [0, 1] range. It preserves the
  shape of the original distribution but is sensitive to outliers
  (a single extreme value compresses all other values toward 0).
- StandardScaler is generally preferred when data is roughly normally
  distributed or when using algorithms sensitive to variance (e.g. PCA,
  linear/logistic regression, SVM). MinMaxScaler is preferred when a
  bounded range is required (e.g. neural network inputs, distance-based
  algorithms like KNN) and outliers are not a concern.
"""
)

print("\n" + "=" * 80)
print("TASK 6: VISUALIZE SALARY — BEFORE vs AFTER STANDARD SCALING")
print("=" * 80)

salary_raw = df["Salary"]
salary_scaled = df_standard_scaled["Salary_Std"]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))


axes[0, 0].hist(salary_raw, bins=15, color="#4C72B0", edgecolor="black")
axes[0, 0].set_title("Salary Histogram (Before Scaling)")
axes[0, 0].set_xlabel("Salary")
axes[0, 0].set_ylabel("Frequency")


axes[0, 1].hist(salary_scaled, bins=15, color="#DD8452", edgecolor="black")
axes[0, 1].set_title("Salary Histogram (After StandardScaler)")
axes[0, 1].set_xlabel("Salary (Standardized)")
axes[0, 1].set_ylabel("Frequency")


axes[1, 0].boxplot(salary_raw, vert=True, patch_artist=True,
                    boxprops=dict(facecolor="#4C72B0"))
axes[1, 0].set_title("Salary Boxplot (Before Scaling)")
axes[1, 0].set_ylabel("Salary")


axes[1, 1].boxplot(salary_scaled, vert=True, patch_artist=True,
                    boxprops=dict(facecolor="#DD8452"))
axes[1, 1].set_title("Salary Boxplot (After StandardScaler)")
axes[1, 1].set_ylabel("Salary (Standardized)")

plt.tight_layout()
plt.savefig("salary_before_after_scaling.png", dpi=150)
plt.show()
print("\nSaved plot -> salary_before_after_scaling.png")

print(
    """
Interpretation:
- The histogram SHAPE (skewness, number of modes, spread pattern) is
  identical before and after scaling — StandardScaler is a linear
  transformation (x - mean) / std, so it does not change the
  distribution's shape, only its scale and position.
- Before scaling, the x-axis shows raw Salary values (e.g. 40,000-130,000).
  After scaling, the x-axis is centered at 0 with most values roughly
  between -3 and +3 (z-scores).
- The boxplot's relative structure (median position, IQR box, whisker
  length, outlier points) is also preserved — only the numeric scale on
  the y-axis changes. Any outliers visible before scaling remain
  outliers after scaling, because StandardScaler does not remove or
  clip extreme values, it only re-centers and re-scales them.
"""
)


print("\n" + "=" * 80)
print("TASK 7: LABEL ENCODING vs ONE HOT ENCODING — Department")
print("=" * 80)

le_dept = LabelEncoder()
department_label_encoded = le_dept.fit_transform(df["Department"])

department_ohe = pd.get_dummies(df["Department"], prefix="Department")

dept_comparison = pd.DataFrame(
    {"Department": df["Department"], "Label_Encoded": department_label_encoded}
)
dept_comparison = pd.concat([dept_comparison, department_ohe], axis=1)

print("\nLabel Encoding mapping for Department:")
for cls, code in zip(le_dept.classes_, le_dept.transform(le_dept.classes_)):
    print(f"  {cls} -> {code}")

print("\nSide-by-side comparison (first 8 rows):")
print(dept_comparison.head(8))

print(
    """
Comparison & Interpretation:
- Label Encoding assigns a single integer (0,1,2,...) to each Department.
  This implies an artificial ORDER/ranking (e.g. Finance=0 < HR=1 < IT=2),
  even though Department is a NOMINAL attribute with no real order.
  A model could wrongly learn that "IT > Finance" numerically.
- One Hot Encoding creates one binary (0/1) column per Department
  category. No category is treated as numerically greater than another,
  so no false ordinal relationship is introduced.
- Conclusion: One Hot Encoding is the correct choice for Department
  (and similarly for City, Work_Mode, Job_Role) because they are nominal
  attributes. Label Encoding is more appropriate for ORDINAL attributes
  such as Education (UG < PG < PhD), where a natural rank order exists.
"""
)

print("\n" + "=" * 80)
print("FINAL PROCESSED DATASET (saved to processed_emp_data.csv)")
print("=" * 80)

df_minmax_scaled.to_csv("processed_emp_data.csv", index=False)
print(df_minmax_scaled.head())
print("\nFinal shape:", df_minmax_scaled.shape)
print("Dharshan Programmer")