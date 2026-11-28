# -*- coding: utf-8 -*-

import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# ==================================================
# 1. DOSYA YOLLARI
# ==================================================

PROJE_KOKU = Path(__file__).resolve().parent.parent

MODEL_YOLU = (
    PROJE_KOKU / "reports" / "model_results" / "random_forest_model.joblib"
)

VEKTORLEYICI_YOLU = (
    PROJE_KOKU / "data" / "processed" / "tfidf_vektorleyici.joblib"
)


# ==================================================
# 2. METIN ON ISLEME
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
        kelime for kelime in kelimeler
        if kelime not in ENGLISH_STOP_WORDS
    ]

    return " ".join(filtrelenmis)


def metni_hazirla(metin):
    metin = temiz_metin(metin)
    metin = durdurma_kelimelerini_kaldir(metin)

    return metin.strip()


# ==================================================
# 3. MODELI VE VEKTORLEYICIYI YUKLE
# ==================================================

def modeli_yukle():
    model = joblib.load(MODEL_YOLU)
    vektorleyici = joblib.load(VEKTORLEYICI_YOLU)

    return model, vektorleyici


# ==================================================
# 4. TAHMIN ISLEMI
# ==================================================

def tahmin_et(metin, model, vektorleyici):
    temiz = metni_hazirla(metin)

    if temiz == "":
        return None

    X = vektorleyici.transform([temiz])

    sahte_olasilik = float(model.predict_proba(X)[0, 1])

    etiket = int(sahte_olasilik >= 0.5)

    return etiket, sahte_olasilik
