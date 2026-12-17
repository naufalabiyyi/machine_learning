import streamlit as st
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="Kalkulator Prediksi Konsumsi BBM",
    layout="centered"
)

st.title(" Kalkulator Prediksi Konsumsi & Biaya BBM")

@st.cache_resource
def load_and_train_model():
    df = pd.read_csv("dataset_konsumsi_bbm.csv")
    X = df.drop(columns=["konsumsi_bbm_liter"])
    y = df["konsumsi_bbm_liter"]

    num_cols = ["jarak_tempuh", "kapasitas_mesin", "kecepatan_rata", "beban_kendaraan"]
    cat_cols = ["jenis_bbm", "kondisi_jalan"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=150, random_state=42))
    ])
    model.fit(X, y)
    return model

model = load_and_train_model()

# Acuan harga default per liter (Rp)
harga_default_bbm = {
    "Pertalite": 10000,
    "Pertamax": 12950,
    "Pertamax Turbo": 14400,
    "Solar / Dex": 6800
}

st.subheader("Input Data Perjalanan & Kendaraan")
col1, col2 = st.columns(2)
with col1:
    jarak_tempuh = st.number_input("Jarak Tempuh (km)", min_value=1.0, max_value=5000.0, value=50.0, step=1.0)
    kapasitas_mesin = st.selectbox("Kapasitas Mesin (cc)", [1000, 1200, 1300, 1500, 1800, 2000, 2400, 2500], index=3)
    jenis_bbm = st.selectbox("Jenis BBM", list(harga_default_bbm.keys()))
with col2:
    kecepatan_rata = st.number_input("Kecepatan Rata-rata (km/jam)", min_value=5.0, max_value=200.0, value=60.0, step=5.0)
    beban_kendaraan = st.number_input("Beban / Muatan (kg)", min_value=0.0, max_value=3000.0, value=150.0, step=10.0)
    kondisi_jalan = st.selectbox("Kondisi Jalan / Lalu Lintas", ["Lancar / Tol", "Dalam Kota / Normal", "Macet / Tanjakan"])

harga_per_liter = st.number_input(
    "Harga BBM per Liter (Rp)",
    min_value=1000,
    max_value=50000,
    value=harga_default_bbm[jenis_bbm],
    step=50
)

submit = st.button("Hitung Prediksi BBM & Biaya", use_container_width=True, type="primary")

if submit:
    input_data = pd.DataFrame({
        "jarak_tempuh": [jarak_tempuh],
        "kapasitas_mesin": [kapasitas_mesin],
        "jenis_bbm": [jenis_bbm],
        "kecepatan_rata": [kecepatan_rata],
        "beban_kendaraan": [beban_kendaraan],
        "kondisi_jalan": [kondisi_jalan]
    })
    
    prediksi_liter = float(model.predict(input_data)[0])
    rasio_kml = jarak_tempuh / prediksi_liter if prediksi_liter > 0 else 0.0
    estimasi_biaya = prediksi_liter * harga_per_liter
    biaya_per_km = estimasi_biaya / jarak_tempuh if jarak_tempuh > 0 else 0.0
    
    st.divider()
    st.subheader("Hasil Prediksi")
    
    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        st.metric(label="Estimasi Total BBM", value=f"{prediksi_liter:.2f} Liter")
    with res_col2:
        st.metric(label="Efisiensi", value=f"{rasio_kml:.2f} km/L")
    with res_col3:
        st.metric(label="Estimasi Biaya BBM", value=f"Rp {estimasi_biaya:,.0f}".replace(",", "."))
    
    st.caption(f"Rata-rata biaya bahan bakar per kilometer: **Rp {biaya_per_km:,.0f} / km**".replace(",", "."))
