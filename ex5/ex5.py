import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

df = sns.load_dataset("titanic")

print("First 5 Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nShape of Dataset:", df.shape)

print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

print("\nTarget Column: survived")

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistical Summary")
print(df.describe())

df = df.drop(['deck', 'embark_town', 'alive', 'class', 'who',
              'adult_male', 'alone'], axis=1)

df['age'] = df['age'].fillna(df['age'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

le = LabelEncoder()

categorical_cols = ['sex', 'embarked']

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

print("\nData after preprocessing")
print(df.head())

X = df.drop("survived", axis=1)
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nAccuracy :", accuracy_score(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(20,10))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Not Survived", "Survived"],
    filled=True,
    rounded=True
)

plt.title("Decision Tree for Titanic Dataset")
plt.show()

new_data = pd.DataFrame({
    'pclass': [3],
    'sex': [1],
    'age': [25],
    'sibsp': [0],
    'parch': [0],
    'fare': [15],
    'embarked': [2]
})

prediction = model.predict(new_data)

print("\nPrediction:")

if prediction[0] == 1:
    print("Passenger Survived")
else:
    print("Passenger Did Not Survive")