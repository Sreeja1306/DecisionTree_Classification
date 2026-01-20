import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------------- Page Config ----------------
st.set_page_config(page_title="Decision Tree Classification", layout="wide")
st.title("End-to-End Decision Tree Classification Application")

# ---------------- Instructions ----------------
st.markdown("""
### Dataset Requirements
- Upload a CSV file
- Target column must be categorical
- Feature columns must be numeric
""")

# ---------------- Step 1: Upload Dataset ----------------
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is None:
    st.warning("Please upload a CSV file to proceed")
    st.stop()

df = pd.read_csv(uploaded_file)
st.success("Dataset loaded successfully")

# ---------------- Step 2: Preview ----------------
st.dataframe(df.head())
st.write("Shape:", df.shape)

# ---------------- Step 3: Select Target ----------------
categorical_cols = df.select_dtypes(include=["object"]).columns

if len(categorical_cols) == 0:
    st.error("No categorical target column found")
    st.stop()

target_col = st.selectbox("Choose target column", categorical_cols)

# ---------------- Step 4: Preprocessing ----------------
X = df.drop(columns=[target_col])
y = LabelEncoder().fit_transform(df[target_col])

non_numeric = X.select_dtypes(exclude=np.number).columns
if len(non_numeric) > 0:
    st.error("Feature columns must be numeric for Decision Tree classification")
    st.write("Non-numeric columns:", list(non_numeric))
    st.stop()

X = X.fillna(X.mean())

st.success("Preprocessing completed")

# ---------------- Step 5: Model Configuration ----------------
max_depth = st.slider("Max Depth", 1, 20, 5)
test_size = st.slider("Test Size", 0.2, 0.4, 0.25)

# ---------------- Step 6: Train-Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

# ---------------- Step 7: Model Training ----------------
model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
model.fit(X_train, y_train)

st.success("Decision Tree classifier trained successfully")

# ---------------- Step 8: Evaluation ----------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

st.metric("Accuracy", f"{acc:.2f}")

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
ax.imshow(cm)
ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center")

st.pyplot(fig)
