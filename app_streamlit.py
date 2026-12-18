import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

st.set_page_config(page_title="Klasifikasi Moda Transportasi", layout="wide")
st.title("Klasifikasi Pemilihan Moda Transportasi Antarkota")
st.caption("Dataset: Mode Choice Sydney–Canberra–Melbourne (Greene & Hensher, 1997) | Pendekatan CRISP-DM Bebas Data Leakage")

@st.cache_data
def load_data():
    path = os.path.join(os.path.dirname(__file__), "FP-DM-D-[216-230-240]-DATASET.csv")
    df = pd.read_csv(path, sep=";")
    mode_map = {1: "Air", 2: "Train", 3: "Bus", 4: "Car"}
    df["mode_label"] = df["mode"].map(mode_map)
    return df

@st.cache_resource
def train_models(df):
    num_features = ["invc", "invt", "hinc", "psize"]
    cat_features = ["mode_label"]
    X = df[num_features + cat_features]
    y = df["choice"].astype(int)
    groups = df["individual"].astype(int)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    X_train, X_test = X.iloc[tr_idx], X.iloc[te_idx]
    y_train, y_test = y.iloc[tr_idx], y.iloc[te_idx]

    prep = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_features),
    ])

    models = {
        "Logistic Regression": LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42),
    }

    fitted, rows, cms = {}, [], {}
    for name, clf in models.items():
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        cms[name] = confusion_matrix(y_test, pred)

        ev = df.iloc[te_idx][["individual", "choice"]].copy()
        ev["prob"] = prob
        t1 = int(ev.loc[ev.groupby("individual")["prob"].idxmax(), "choice"].sum())

        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, pred), 3),
            "Precision": round(precision_score(y_test, pred), 3),
            "Recall": round(recall_score(y_test, pred), 3),
            "F1-Score": round(f1_score(y_test, pred), 3),
            "ROC-AUC": round(roc_auc_score(y_test, prob), 3),
            "Top-1 Trip (42)": f"{t1}/42 ({t1/42*100:.1f}%)",
        })
    return fitted, pd.DataFrame(rows), cms

df = load_data()
fitted, res_df, cms = train_models(df)

tab1, tab2, tab3 = st.tabs(["1. Ringkasan & EDA", "2. Hasil Modeling", "3. Simulasi Prediksi"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Observasi", f"{len(df)} baris")
    c2.metric("Jumlah Perjalanan", f"{df['individual'].nunique()} individu")
    c3.metric("Alternatif Moda", "4 (Air, Train, Bus, Car)")
    c4.metric("Missing Value", "0")

    chosen = df[df["choice"] == 1]["mode_label"].value_counts().reset_index()
    chosen.columns = ["Moda", "Jumlah"]
    fig_bar = px.bar(chosen, x="Moda", y="Jumlah", color="Moda", title="Distribusi Moda yang Dipilih (n=210)")
    st.plotly_chart(fig_bar, use_container_width=True)

    moda_filter = st.multiselect("Filter Moda untuk Boxplot:", ["Air", "Train", "Bus", "Car"], default=["Air", "Train", "Bus", "Car"])
    sub = df[df["mode_label"].isin(moda_filter)].copy()
    sub["Status"] = sub["choice"].map({0: "Tidak Dipilih", 1: "Dipilih"})
    col_a, col_b = st.columns(2)
    col_a.plotly_chart(px.box(sub, x="mode_label", y="invc", color="Status", title="Biaya (invc) per Moda"), use_container_width=True)
    col_b.plotly_chart(px.box(sub, x="mode_label", y="invt", color="Status", title="Waktu Tempuh (invt) per Moda"), use_container_width=True)

    st.subheader("Bukti Audit Data Leakage pada `ttme`")
    st.info("Variabel `ttme` dihapus dari pemodelan utama karena pada opsi yang tidak dipilih hanya berisi 2 nilai imputasi konstan per moda.")
    st.dataframe(df.groupby(["mode_label", "choice"])["ttme"].agg(["nunique", "min", "max"]).reset_index(), use_container_width=True)

with tab2:
    st.subheader("Perbandingan Performa Model (Test Set, 168 observasi / 42 perjalanan)")
    st.dataframe(res_df, use_container_width=True)

    fig_cmp = px.bar(
        res_df.melt(id_vars="Model", value_vars=["Accuracy", "F1-Score", "ROC-AUC"]),
        x="Model", y="value", color="variable", barmode="group",
        title="Perbandingan Accuracy, F1-Score, dan ROC-AUC"
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    chosen_model = st.selectbox("Pilih Model untuk Melihat Confusion Matrix:", list(cms.keys()), index=2)
    cm_fig = px.imshow(
        cms[chosen_model], text_auto=True,
        x=["Pred: 0 (Tidak)", "Pred: 1 (Dipilih)"],
        y=["Aktual: 0 (Tidak)", "Aktual: 1 (Dipilih)"],
        color_continuous_scale="Blues", title=f"Confusion Matrix — {chosen_model}"
    )
    st.plotly_chart(cm_fig, use_container_width=True)

with tab3:
    st.subheader("Simulasi Prediksi Peluang Moda Dipilih (Random Forest)")
    col1, col2 = st.columns(2)
    with col1:
        mode_in = st.selectbox("Moda Transportasi:", ["Air", "Train", "Bus", "Car"])
        invc_in = st.slider("Biaya Perjalanan (invc, AUD):", 2, 180, 40)
        invt_in = st.slider("Waktu Tempuh (invt, menit):", 60, 1440, 350)
    with col2:
        hinc_in = st.slider("Pendapatan Rumah Tangga (hinc, ribu AUD):", 2, 72, 35)
        psize_in = st.slider("Ukuran Rombongan (psize, orang):", 1, 6, 1)

    if st.button("Hitung Peluang Pemilihan"):
        inp = pd.DataFrame([{
            "invc": invc_in, "invt": invt_in, "hinc": hinc_in,
            "psize": psize_in, "mode_label": mode_in
        }])
        prob = fitted["Random Forest"].predict_proba(inp)[0, 1]
        st.metric(f"Peluang {mode_in} Dipilih", f"{prob*100:.1f}%")
        if prob >= 0.5:
            st.success("Model memprediksi moda ini **cenderung DIPILIH** pada profil perjalanan tersebut.")
        else:
            st.warning("Model memprediksi moda ini **cenderung TIDAK DIPILIH** pada profil perjalanan tersebut.")