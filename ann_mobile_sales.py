import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Load Dataset
data = pd.read_csv("mobile_sales_dataset.csv")

# Clean column names and text values
data.columns = data.columns.str.strip()

for col in data.select_dtypes(include="object").columns:
    data[col] = data[col].str.strip()

# Remove rows where target is missing
data = data.dropna(subset=["Channel"])

# Remove unnecessary columns
data = data.drop(
    ["Sale_ID", "Date", "Revenue_INR",
     "Payment_Method", "Return_Flag", "Customer_Rating"],
    axis=1,
    errors="ignore"
)

# Encode target column
le = LabelEncoder()
y = le.fit_transform(data["Year"])

# Split features and target
X = data.drop("Year", axis=1)

# Identify numerical and categorical columns
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

# Numerical preprocessing
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Apply preprocessing
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# Build ANN model
ann = Sequential()

ann.add(Dense(
    units=64,
    activation="relu",
    input_shape=(X_train.shape[1],)
))

ann.add(Dropout(0.2))
ann.add(Dense(units=32, activation="relu"))

ann.add(Dense(
    units=len(le.classes_),
    activation="softmax"
))

# Compile model
ann.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train model
history = ann.fit(
    X_train,
    y_train,
    batch_size=32,
    epochs=50,
    validation_split=0.2
)

# Prediction
y_prob = ann.predict(X_test)
y_pred = np.argmax(y_prob, axis=1)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=[str(cls) for cls in le.classes_]
))
