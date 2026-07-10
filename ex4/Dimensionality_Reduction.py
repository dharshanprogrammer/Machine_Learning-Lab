"""
Ex-4: Dimensionality Reduction using Principal Component Analysis (PCA)
Dataset : Iris Dataset (Scikit-learn)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)

print("=" * 80)
print("TASK 1 & 2: LOAD IRIS DATASET AND DISPLAY FIRST 5 RECORDS")
print("=" * 80)

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target
df["species_name"] = df["species"].map(dict(enumerate(iris.target_names)))

print("\nFirst 5 records:")
print(df.head())
print("\nDataset shape (before PCA):", df.shape)


print("\n" + "=" * 80)
print("TASK 3: STANDARDIZE ALL FEATURES")
print("=" * 80)

X = df[iris.feature_names]          # only the 4 numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nBefore Standardization (describe):")
print(X.describe())

X_scaled_df = pd.DataFrame(X_scaled, columns=iris.feature_names)
print("\nAfter Standardization (describe):")
print(X_scaled_df.describe())


print("\n" + "=" * 80)
print("TASK 4: APPLY PCA WITH 2 COMPONENTS")
print("=" * 80)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("\nPCA object fitted with n_components = 2")


print("\n" + "=" * 80)
print("TASK 5: DISPLAY THE TRANSFORMED DATASET")
print("=" * 80)

df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
df_pca["species"] = df["species"]
df_pca["species_name"] = df["species_name"]

print("\nTransformed dataset (first 5 rows):")
print(df_pca.head())


print("\n" + "=" * 80)
print("TASK 6: EXPLAINED VARIANCE RATIO")
print("=" * 80)

explained_variance = pca.explained_variance_ratio_
print(f"\nPC1 explains : {explained_variance[0]*100:.2f}% of variance")
print(f"PC2 explains : {explained_variance[1]*100:.2f}% of variance")


print("\n" + "=" * 80)
print("TASK 7: TOTAL VARIANCE RETAINED")
print("=" * 80)

total_variance_retained = np.sum(explained_variance) * 100
print(f"\nTotal variance retained by PC1 + PC2 = {total_variance_retained:.2f}%")


print("\n" + "=" * 80)
print("TASK 8: SCATTER PLOT OF PC1 vs PC2")
print("=" * 80)

plt.figure(figsize=(8, 6))
colors = ["#4C72B0", "#DD8452", "#55A868"]

for i, species_name in enumerate(iris.target_names):
    subset = df_pca[df_pca["species"] == i]
    plt.scatter(
        subset["PC1"],
        subset["PC2"],
        label=species_name,
        color=colors[i],
        edgecolor="black",
        s=60,
    )

plt.xlabel(f"PC1 ({explained_variance[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({explained_variance[1]*100:.1f}% variance)")
plt.title("PCA of Iris Dataset (4 Features -> 2 Principal Components)")
plt.legend(title="Species")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("iris_pca_scatter.png", dpi=150)
plt.show()
print("\nSaved plot -> iris_pca_scatter.png")


print("\n" + "=" * 80)
print("TASK 9: COMPARE DATASET SHAPE BEFORE AND AFTER PCA")
print("=" * 80)

print(f"\nShape before PCA (features only): {X.shape}   -> 4 columns (features)")
print(f"Shape after PCA               : {X_pca.shape}   -> 2 columns (principal components)")


print("\n" + "=" * 80)
print("TASK 10: OBSERVATIONS")
print("=" * 80)

print(
    """
Observations:
1. The original Iris dataset has 4 correlated numerical features (sepal
   length/width, petal length/width). PCA re-expresses this data using
   2 new uncorrelated axes (PC1, PC2) that capture the maximum possible
   variance from the original 4 dimensions.

2. Standardization (mean=0, std=1) was applied before PCA because PCA is
   variance-sensitive — features measured on larger scales would
   otherwise dominate the principal components purely due to scale, not
   actual importance.

3. PC1 alone explains the majority of the variance (~72-73%), and PC1 +
   PC2 together retain roughly 95-96% of the total variance in the
   dataset. This means we can visualize/analyze the data in 2D with only
   a small loss of information.

4. The scatter plot shows that the "setosa" species forms a clearly
   separate, well-isolated cluster along PC1, while "versicolor" and
   "virginica" overlap partially — this mirrors the known biological
   similarity between those two species and shows PCA preserves
   meaningful class separation even after dimensionality reduction.

5. Dataset shape reduced from (150, 4) to (150, 2), confirming PCA
   successfully compressed the feature space by half while retaining
   most of the informative variance — useful for faster training,
   visualization, and reducing multicollinearity in downstream models.
"""
)

print("\n" + "=" * 80)
print("SAVING TRANSFORMED DATASET")
print("=" * 80)
df_pca.to_csv("iris_pca_transformed.csv", index=False)
print("Saved -> iris_pca_transformed.csv")
print(df_pca.head())