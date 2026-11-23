# -*- coding: utf-8 -*-
"""
FakeJob Detection - Streamlit arayuzu (Hafta 7)

Calistirma (proje kok klasorunde):
    streamlit run app.py
"""

import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# ==================================================
# 1. DOSYA YOLLARI
# ==================================================

PROJE_KOKU = Path(__file__).resolve().parent

MODEL_YOLU = (
    PROJE_KOKU / "reports" / "model_results" / "random_forest_model.joblib"
)
VEKTORLEYICI_YOLU = (
    PROJE_KOKU / "data" / "processed" / "tfidf_vektorleyici.joblib"
)


# ==================================================
# 2. ON ISLEME 
# ==================================================

def temiz_metin(metin):
    if pd.isna(metin):
        return ""

    metin = str(metin).lower()
    metin = re.sub(r"<[^>]+>", " ", metin)
    metin = re.sub(r"[^\w\s]", " ", metin, flags=re.UNICODE)
    metin = re.sub(r"_+", " ", metin)
    metin = re.sub(r"\s+", " ", metin).strip()

    return metin


def durdurma_kelimelerini_kaldir(metin):
    kelimeler = metin.split()
    filtrelenmis = [
        kelime for kelime in kelimeler if kelime not in ENGLISH_STOP_WORDS
    ]
    return " ".join(filtrelenmis)


def metni_hazirla(metin):
    metin = temiz_metin(metin)
    metin = durdurma_kelimelerini_kaldir(metin)
    return metin.strip()


# ==================================================
# 3. MODELI YUKLE
# ==================================================

@st.cache_resource
def modeli_yukle():
    model = joblib.load(MODEL_YOLU)
    vektorleyici = joblib.load(VEKTORLEYICI_YOLU)
    return model, vektorleyici


def tahmin_et(metin, model, vektorleyici):
    temiz = metni_hazirla(metin)

    if temiz == "":
        return None

    X = vektorleyici.transform([temiz])
    sahte_olasilik = float(model.predict_proba(X)[0, 1])
    etiket = int(sahte_olasilik >= 0.5)

    return etiket, sahte_olasilik


# ==================================================
# 4. ARAYUZ
# ==================================================

st.set_page_config(
    page_title="Sahte İş İlanı Tespiti",
    page_icon="🔍",
    layout="centered",
)

st.title("🔍 Sahte İş İlanı Tespiti")
st.caption(
    "FakeJob Detection | Fırat Üniversitesi Bilgisayar Mühendisliği "
    "Tasarım Dersi"
)

st.write(
    "İş ilanının metnini aşağıdaki alana yapıştırın. Sistem, Random Forest "
    "modeli ile ilanın sahte olma olasılığını tahmin eder."
)

st.info(
    "Model İngilizce iş ilanları ile eğitilmiştir. En iyi sonuç için ilan "
    "metnini İngilizce girin. İlan başlığı, şirket tanıtımı, açıklama, "
    "gereksinimler ve yan haklar kısımlarını birlikte yapıştırabilirsiniz."
)

try:
    model, vektorleyici = modeli_yukle()
except FileNotFoundError as hata:
    st.error(
        "Model dosyaları bulunamadı. Aşağıdaki dosyaların var olduğundan "
        "emin olun:\n\n"
        f"- {MODEL_YOLU}\n- {VEKTORLEYICI_YOLU}"
    )
    st.stop()

ilan_metni = st.text_area(
    "İlan metni",
    height=300,
    placeholder="Örnek: We are looking for a data entry clerk to work from "
    "home. No experience needed. Earn $5000 weekly...",
)

if st.button("Tahmin Et", type="primary"):
    if ilan_metni.strip() == "":
        st.warning("Lütfen önce bir ilan metni girin.")
    else:
        sonuc = tahmin_et(ilan_metni, model, vektorleyici)

        if sonuc is None:
            st.warning(
                "Girilen metin temizlendikten sonra analiz edilebilecek "
                "kelime kalmadı. Lütfen daha açıklayıcı bir ilan metni girin."
            )
        else:
            etiket, sahte_olasilik = sonuc
            gercek_olasilik = 1 - sahte_olasilik

            st.subheader("Tahmin Sonucu")

            if etiket == 1:
                st.error("⚠️ Bu ilan SAHTE olarak tahmin edildi.")
            else:
                st.success("✅ Bu ilan GERÇEK olarak tahmin edildi.")

            col1, col2 = st.columns(2)
            col1.metric("Sahte olma olasılığı", f"%{sahte_olasilik * 100:.1f}")
            col2.metric("Gerçek olma olasılığı", f"%{gercek_olasilik * 100:.1f}")

            st.progress(min(max(sahte_olasilik, 0.0), 1.0))

st.divider()
st.caption(
    "⚠️ Bu sonuç bir tahmin niteliğindedir ve kesin bir doğrulama değildir. "
    "Başvuru yapmadan önce şirketi ve ilanı resmi kaynaklardan ayrıca "
    "kontrol ediniz."
)
