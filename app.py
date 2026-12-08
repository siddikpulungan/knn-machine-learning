"""
app.py — Deteksi Serangan DDoS dengan K-Nearest Neighbors (KNN)
Proyek 02 · Machine Learning for Network Data · D4 TRKJ, Universitas Bung Hatta

Aplikasi ini memuat pipeline KNN (scaler + SMOTE + KNN) yang dilatih di Colab
dan menyediakan empat tab:
  1. Prediksi dari CSV     — unggah flow, lihat berapa yang terdeteksi DDoS
  2. Input manual          — isi beberapa fitur, lihat prediksi satu flow
  3. Simulasi real-time    — ATUR JUMLAH/INTENSITAS SERANGAN, lihat deteksi live
  4. Tentang model         — metrik dan info pipeline

CATATAN ETIKA: Tab "Simulasi real-time" TIDAK menyerang jaringan apa pun.
Ia membangkitkan/memutar ulang baris fitur flow (angka) untuk menguji detektor.
Tidak ada paket yang dikirim ke host mana pun.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from simulator import TrafficSimulator

st.set_page_config(page_title="Deteksi DDoS · KNN", page_icon="🛡️", layout="wide")

MODEL_PATH = Path("model/knn_ddos.joblib")
META_PATH = Path("model/metadata.json")
SAMPLE_PATH = Path("data/sample_flows.csv")


@st.cache_resource
def load_model():
    import joblib
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    return model, meta


@st.cache_data
def load_sample():
    if SAMPLE_PATH.exists():
        return pd.read_csv(SAMPLE_PATH)
    return None


def align_columns(df: pd.DataFrame, features, defaults: dict):
    """Samakan kolom df dengan fitur yang dipakai model; isi yang hilang."""
    df = df.copy()
    missing = [f for f in features if f not in df.columns]
    for f in missing:
        df[f] = defaults.get(f, 0.0)
    df = df[features].apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).fillna(df.median(numeric_only=True)).fillna(0.0)
    return df, missing


try:
    model, meta = load_model()
    FEATURES = meta.get("features", [])
    DEFAULTS = meta.get("feature_defaults", {})
    MODEL_OK = True
except Exception as e:  # noqa: BLE001
    MODEL_OK = False
    LOAD_ERR = str(e)

st.title("🛡️ Deteksi Serangan DDoS dengan K-Nearest Neighbors")
st.caption("Proyek 02 · Machine Learning for Network Data · D4 Teknologi Rekayasa Komputer Jaringan")

if not MODEL_OK:
    st.error(
        "Model belum dapat dimuat. Pastikan folder **model/** (knn_ddos.joblib + "
        "metadata.json) hasil Colab berada di samping app.py.\n\n"
        f"Pesan: {LOAD_ERR}"
    )
    st.stop()

# ---- Sidebar ----
with st.sidebar:
    st.header("Pengaturan")
    threshold = st.slider("Ambang probabilitas DDoS", 0.0, 1.0, 0.50, 0.01,
                          help="Flow dengan probabilitas DDoS ≥ ambang ditandai sebagai serangan.")
    st.divider()
    st.subheader("Metrik model")
    m = meta.get("metrics", {})
    st.metric("F1-macro (uji)", f"{m.get('f1_macro', float('nan')):.3f}")
    st.metric("Recall DDoS", f"{m.get('recall_ddos', float('nan')):.3f}")
    st.metric("FPR (alarm palsu)", f"{m.get('fpr', float('nan')):.3f}")
    st.caption(f"k = {meta.get('best_params', {}).get('knn__n_neighbors', '?')} · "
               f"fitur = {len(FEATURES)}")


def predict_proba(df_features: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(df_features)[:, 1]
    return model.predict(df_features).astype(float)


tab1, tab2, tab3, tab4 = st.tabs(
    ["📄 Prediksi dari CSV", "✍️ Input manual", "📡 Simulasi real-time", "ℹ️ Tentang model"]
)

# ========================= TAB 1: CSV =========================
with tab1:
    st.subheader("Prediksi dari file CSV")
    up = st.file_uploader("Unggah CSV flow jaringan", type=["csv"])
    sample = load_sample()
    if up is not None:
        raw = pd.read_csv(up)
    elif sample is not None and st.checkbox("Pakai data contoh", value=True):
        raw = sample.copy()
    else:
        raw = None

    if raw is not None:
        X, missing = align_columns(raw, FEATURES, DEFAULTS)
        proba = predict_proba(X)
        pred = (proba >= threshold).astype(int)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total flow", f"{len(pred):,}")
        c2.metric("Terdeteksi DDoS", f"{int(pred.sum()):,}")
        c3.metric("Proporsi DDoS", f"{pred.mean():.1%}")
        if missing:
            st.warning(f"{len(missing)} kolom tidak ada di CSV dan diisi nilai default.")
        label_col = next((c for c in raw.columns if c.lower() in ("label", "y", "class")), None)
        if label_col is not None:
            yt = pd.to_numeric(raw[label_col], errors="coerce").fillna(0)
            yt = (yt > 0).astype(int) if yt.max() <= 1 else (raw[label_col].astype(str).str.upper()
                                                             .ne("BENIGN").astype(int))
            st.info(f"Akurasi terhadap kolom label: {(pred == yt).mean():.1%}")
        out = raw.copy()
        out["proba_ddos"] = proba.round(4)
        out["prediksi"] = np.where(pred == 1, "DDoS", "Normal")
        st.dataframe(out.head(300), use_container_width=True)
        st.download_button("Unduh hasil CSV", out.to_csv(index=False).encode(),
                           "hasil_prediksi.csv", "text/csv")

# ========================= TAB 2: MANUAL =========================
with tab2:
    st.subheader("Prediksi satu flow dari input manual")
    top = meta.get("top_features", FEATURES[:8])
    cols = st.columns(2)
    vals = {}
    for i, f in enumerate(top):
        d = float(DEFAULTS.get(f, 0.0))
        vals[f] = cols[i % 2].number_input(f, value=d, format="%.4f")
    if st.button("Prediksi flow ini", type="primary"):
        row = pd.DataFrame([{**DEFAULTS, **vals}])
        X, _ = align_columns(row, FEATURES, DEFAULTS)
        p = float(predict_proba(X)[0])
        if p >= threshold:
            st.error(f"⚠️ Terdeteksi **DDoS** — probabilitas {p:.1%}")
        else:
            st.success(f"✅ Trafik **normal** — probabilitas DDoS {p:.1%}")

# ========================= TAB 3: SIMULASI REAL-TIME =========================
with tab3:
    st.subheader("Simulasi deteksi real-time")
    st.info(
        "Simulasi ini **tidak menyerang jaringan apa pun**. Ia membangkitkan atau "
        "memutar ulang baris fitur flow untuk menguji detektor saat intensitas "
        "serangan dinaikkan. Atur jumlah serangan lewat kontrol di bawah.",
        icon="🔒",
    )

    @st.cache_resource
    def get_simulator():
        sim = TrafficSimulator(FEATURES)
        s = load_sample()
        if s is not None:
            lc = next((c for c in s.columns if c.lower() in ("label", "y", "class")), None)
            if lc is not None:
                Xs, _ = align_columns(s, FEATURES, DEFAULTS)
                yv = s[lc]
                yv = (pd.to_numeric(yv, errors="coerce").fillna(0) > 0).astype(int) \
                    if pd.to_numeric(yv, errors="coerce").notna().all() \
                    else yv.astype(str).str.upper().ne("BENIGN").astype(int)
                sim.fit_replay(Xs, yv).fit_synthetic(Xs, yv)
        return sim

    sim = get_simulator()
    c1, c2, c3 = st.columns(3)
    flows_per_tick = c1.slider("Flow per detik", 50, 5000, 500, 50)
    attack_pct = c2.slider("Intensitas serangan (% flow DDoS)", 0, 100, 20, 5,
                           help="Inilah 'jumlah serangan': berapa persen flow yang berupa DDoS.")
    duration = c3.slider("Durasi simulasi (detik)", 5, 60, 20, 5)

    if st.button("▶️ Mulai simulasi", type="primary"):
        chart = st.empty()
        ph = st.empty()
        history = pd.DataFrame(columns=["DDoS terdeteksi", "Normal"])
        tot = det = tp = fn = fp = 0
        bar = st.progress(0.0)
        for t in range(int(duration)):
            Xb, yb = sim.batch(flows_per_tick, attack_pct / 100.0)
            proba = predict_proba(Xb)
            pred = (proba >= threshold).astype(int)
            tot += len(pred); det += int(pred.sum())
            tp += int(((pred == 1) & (yb == 1)).sum())
            fn += int(((pred == 0) & (yb == 1)).sum())
            fp += int(((pred == 1) & (yb == 0)).sum())
            history.loc[t + 1] = [int(pred.sum()), int((pred == 0).sum())]
            chart.line_chart(history)
            recall = tp / (tp + fn) if (tp + fn) else float("nan")
            with ph.container():
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total flow", f"{tot:,}")
                k2.metric("Terdeteksi DDoS", f"{det:,}")
                k3.metric("Recall DDoS", f"{recall:.1%}")
                k4.metric("Alarm palsu (FP)", f"{fp:,}")
            bar.progress((t + 1) / duration)
            time.sleep(1.0)
        st.success(f"Selesai. Dari {tot:,} flow, {det:,} ditandai DDoS. "
                   f"Recall akhir {tp/(tp+fn) if (tp+fn) else float('nan'):.1%}.")

# ========================= TAB 4: TENTANG =========================
with tab4:
    st.subheader("Tentang model")
    st.write(f"**Dataset:** {meta.get('dataset', 'CIC-DDoS2019 (Kaggle)')}")
    st.write(f"**Algoritma:** K-Nearest Neighbors dalam pipeline "
             f"(scaler → SMOTE → KNN). Parameter terbaik: {meta.get('best_params', {})}")
    if meta.get("metrics"):
        st.table(pd.DataFrame([meta["metrics"]]).T.rename(columns={0: "Nilai"}))
    if meta.get("feature_importance"):
        imp = pd.Series(meta["feature_importance"]).sort_values()
        st.bar_chart(imp)
