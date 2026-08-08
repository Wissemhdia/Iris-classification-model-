import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score 

# --- Load data ---
df = pd.read_csv("Iris.csv")  # note the capital I to match your actual filename

# --- Prep data ---
df = df.drop(columns=['Id'])
# TODO 2: split into features (X) and target (y)
# X = the 4 measurement columns, y = the 'Species' column
X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
y = df['Species']

# TODO 3: split into train/test sets
# use test_size=0.2 and set random_state to any fixed number (e.g. 42) for reproducibility
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Train model ---
model = KNeighborsClassifier(n_neighbors=3)

# TODO 4: fit the model on the training data
model.fit(X_train, y_train)

# --- Predict & evaluate ---
# TODO 5: get predictions on X_test
y_pred = model.predict(X_test)

# TODO 6: compute and print accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# TODO 7: run 5-fold cross-validation on the full X, y using the same model
scores = cross_val_score(model, X, y, cv=5)

print("\nCross-validation scores:", scores)
print("Mean CV accuracy:", scores.mean())
print("Std deviation:", scores.std())