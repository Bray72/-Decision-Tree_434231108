import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
data = pd.read_csv("diabetes.csv")

st.title("🩺 Praktikum Decision Tree - Prediksi Diabetes")

st.header("1. Import Library")
st.code("""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
""", language="python")

st.header("2. Menampilkan Data")
st.dataframe(data.head())

st.header("3. Grouping")
st.write("Distribusi data berdasarkan kolom **Outcome**:")
st.bar_chart(data["Outcome"].value_counts())

st.header("4. Training dan Testing")
X = data.drop("Outcome", axis=1)
y = data["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

st.write("Jumlah data Training:", X_train.shape[0])
st.write("Jumlah data Testing:", X_test.shape[0])

st.header("5. Decision Tree")
model = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
model.fit(X_train, y_train)
st.success("Model Decision Tree berhasil dibuat ✅")

st.header("6. Prediksi Akurasi")
y_pred = model.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)
st.write("Akurasi Model:", akurasi)

st.header("7. Classification Report")
report = classification_report(y_test, y_pred, target_names=["Tidak Diabetes", "Diabetes"])
st.text(report)

st.header("8. Visualisasi Decision Tree")
fig, ax = plt.subplots(figsize=(15, 8))
plot_tree(model, feature_names=X.columns, class_names=["Tidak Diabetes", "Diabetes"], filled=True, 
          fontsize=8, ax=ax)
st.pyplot(fig)

st.header("9. Klasifikasi / Prediksi Input")
st.write("Masukkan data untuk prediksi:")

col1, col2 = st.columns(2)
with col1:
    preg = st.number_input("Kehamilan", 0, 20, 1)
    gluc = st.number_input("Glukosa", 0, 200, 100)
    bp = st.number_input("Tekanan Darah", 0, 150, 70)
    skin = st.number_input("Ketebalan Kulit", 0, 100, 20)
with col2:
    insulin = st.number_input("Insulin", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = st.number_input("Usia", 0, 120, 30)

if st.button("Prediksi"):
    input_data = np.array([[preg, gluc, bp, skin, insulin, bmi, dpf, age]])
    pred = model.predict(input_data)[0]
    hasil = "Diabetes" if pred == 1 else "Tidak Diabetes"
    st.success(f"Hasil Prediksi: **{hasil}**")
