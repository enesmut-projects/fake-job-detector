# -*- coding: utf-8 -*-
"""
FakeJob Detection - Streamlit arayuzu (Hafta 8)

Calistirma:
    streamlit run app.py
"""

import streamlit as st

from src.prediction import (
    MODEL_YOLU,
    VEKTORLEYICI_YOLU,
    modeli_yukle as modeli_yukle_dosyadan,
    tahmin_et,
)


# Modeli önbelleğe alarak yükleme
@st.cache_resource
def modeli_yukle():
    return modeli_yukle_dosyadan()


# ==================================================
# ARAYUZ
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


# Model dosyalarını yükleme
try:
    model, vektorleyici = modeli_yukle()

except FileNotFoundError:
    st.error(
        "Model dosyaları bulunamadı. Aşağıdaki dosyaların var olduğundan "
        "emin olun:\n\n"
        f"- {MODEL_YOLU}\n- {VEKTORLEYICI_YOLU}"
    )
    st.stop()


# İlan metni giriş alanı
ilan_metni = st.text_area(
    "İlan metni",
    height=300,
    placeholder="Örnek: We are looking for a data entry clerk to work from "
    "home. No experience needed. Earn $5000 weekly...",
)


# Tahmin işlemi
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

            col1.metric(
                "Sahte olma olasılığı",
                f"%{sahte_olasilik * 100:.1f}"
            )

            col2.metric(
                "Gerçek olma olasılığı",
                f"%{gercek_olasilik * 100:.1f}"
            )

            st.progress(min(max(sahte_olasilik, 0.0), 1.0))


st.divider()

st.caption(
    "⚠️ Bu sonuç bir tahmin niteliğindedir ve kesin bir doğrulama değildir. "
    "Başvuru yapmadan önce şirketi ve ilanı resmi kaynaklardan ayrıca "
    "kontrol ediniz."
)