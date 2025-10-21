import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- 🌸 Konfigurasi Tampilan ---
st.set_page_config(page_title="SVM Learning Dashboard", layout="wide")
sns.set_style("whitegrid")
st.title("🧠 SVM Learning Dashboard – Linear, Polynomial & RBF Kernel")
st.caption("Belajar Support Vector Machine secara interaktif menggunakan dataset **Iris** 🌷")

# --- 📘 Penjelasan Umum ---
with st.expander("ℹ️ Tentang SVM dan Kernel"):
    st.markdown("""
    **Support Vector Machine (SVM)** adalah algoritma pembelajaran mesin untuk klasifikasi.
    SVM mencari *garis pemisah (hyperplane)* terbaik yang memisahkan data dari tiap kelas.  

    **Jenis kernel:**
    - 🔹 **Linear:** Data bisa dipisahkan dengan garis lurus.
    - 🔹 **Polynomial:** Cocok untuk hubungan non-linear.
    - 🔹 **RBF:** Membuat batas non-linear halus untuk data kompleks.
    """)

# --- 📂 Load Dataset ---
st.header("📂 Dataset: Iris Flower")
df = pd.read_csv("Iris.csv")
st.dataframe(df, use_container_width=True)

# --- 📊 Distribusi Data per Kelas ---
st.subheader("📊 Distribusi Jumlah Data Tiap Spesies")
count_df = df["Species"].value_counts().reset_index()
count_df.columns = ["Spesies", "Jumlah Data"]
st.table(count_df)

# Diagram batang compact
fig, ax = plt.subplots(figsize=(5, 3))
colors = ["#A2CFFE", "#FFB5E8", "#BFFCC6"]
bars = ax.bar(count_df["Spesies"], count_df["Jumlah Data"], color=colors, edgecolor="black")
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.3, str(int(bar.get_height())),
            ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_title("Distribusi Data per Spesies", fontsize=12, fontweight="bold")
ax.set_ylabel("Jumlah Data")
ax.set_ylim(0, max(count_df["Jumlah Data"])+5)
st.pyplot(fig)

# --- ✂️ Split Data ---
X = df.iloc[:, 1:5]
y = df["Species"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

st.header("✂️ Data Train & Test Terpisah")
tab1, tab2 = st.tabs(["Train Data", "Test Data"])

# --- X_train ---
with st.expander("📦 Lihat X_train"):
    st.dataframe(
        X_train.style.background_gradient(cmap="Blues").format("{:.2f}"), 
        use_container_width=True, height=250
    )

# --- y_train ---
with st.expander("📦 Lihat y_train"):
    st.dataframe(
        pd.DataFrame(y_train, columns=["Species"]).style.highlight_max(axis=0, color="#FFDD99"), 
        use_container_width=True, height=150
    )

# --- X_test ---
with st.expander("📦 Lihat X_test"):
    st.dataframe(
        X_test.style.background_gradient(cmap="Greens").format("{:.2f}"), 
        use_container_width=True, height=250
    )

# --- y_test ---
with st.expander("📦 Lihat y_test"):
    st.dataframe(
        pd.DataFrame(y_test, columns=["Species"]).style.highlight_max(axis=0, color="#FFDD99"), 
        use_container_width=True, height=150
    )



# --- ⚙️ Training & Evaluasi ---
st.header("⚙️ Training Model & Evaluasi Kernel")
kernels = ["linear", "poly", "rbf"]
results = []

for kernel in kernels:
    model = svm.SVC(kernel=kernel)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    precision = np.mean([v["precision"] for v in report.values() if isinstance(v, dict)])
    recall = np.mean([v["recall"] for v in report.values() if isinstance(v, dict)])
    f1 = np.mean([v["f1-score"] for v in report.values() if isinstance(v, dict)])

    results.append({
        "Kernel": kernel,
        "Akurasi": acc,
        "Presisi": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    # Visualisasi Confusion Matrix
    st.markdown(f"### 🔹 Kernel: **{kernel.upper()}**")
    col1, col2 = st.columns(2)
    with col1:
        st.write("📋 **Classification Report**")
        report_df = pd.DataFrame(report).transpose().round(3)
        st.dataframe(report_df, use_container_width=True)
    with col2:
        st.write("🎯 **Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(4,3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrBr", cbar=False, ax=ax)
        ax.set_title(f"{kernel.upper()} Confusion Matrix")
        st.pyplot(fig)

# --- 📊 Perbandingan Kernel ---
st.header("📊 Perbandingan Kinerja Kernel SVM")
df_results = pd.DataFrame(results)
st.dataframe(df_results.style.format({
    col: "{:.3f}" for col in df_results.select_dtypes(float).columns
}), use_container_width=True)

# Grafik perbandingan
fig, ax = plt.subplots(figsize=(8, 5))
df_melt = df_results.melt("Kernel", var_name="Metric", value_name="Score")
sns.barplot(x="Kernel", y="Score", hue="Metric", data=df_melt, palette="pastel", ax=ax)
ax.set_title("Perbandingan Kinerja Kernel SVM", fontsize=14)
ax.legend(loc="lower right")
st.pyplot(fig)

# --- 🔮 Prediksi Manual ---
st.header("🔮 Prediksi Manual")
st.markdown("Masukkan nilai fitur untuk memprediksi jenis bunga iris.")

col1, col2, col3, col4 = st.columns(4)
with col1: sepal_length = st.number_input("Sepal Length", 0.0, 10.0, 5.1)
with col2: sepal_width = st.number_input("Sepal Width", 0.0, 10.0, 3.5)
with col3: petal_length = st.number_input("Petal Length", 0.0, 10.0, 1.4)
with col4: petal_width = st.number_input("Petal Width", 0.0, 10.0, 0.2)

kernel_choice = st.selectbox("Pilih Kernel:", kernels)

if st.button("Prediksi Sekarang 🚀"):
    model = svm.SVC(kernel=kernel_choice)
    model.fit(X_train, y_train)
    prediction = model.predict([[sepal_length, sepal_width, petal_length, petal_width]])
    st.success(f"Hasil Prediksi: **{prediction[0]}** 🌸")

    # Visualisasi posisi titik prediksi
    fig, ax = plt.subplots(figsize=(6,4))
    sns.scatterplot(x=X["PetalLengthCm"], y=X["PetalWidthCm"], hue=y, palette="pastel", s=80, ax=ax)
    ax.scatter(petal_length, petal_width, color="red", s=150, label="Prediksi", edgecolor="black")
    ax.set_xlabel("Petal Length")
    ax.set_ylabel("Petal Width")
    ax.set_title("Posisi Titik Prediksi di Scatterplot")
    ax.legend()
    st.pyplot(fig)
