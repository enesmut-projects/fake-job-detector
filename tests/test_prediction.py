# -*- coding: utf-8 -*-

import numpy as np
import pytest

from src.prediction import (
    temiz_metin,
    durdurma_kelimelerini_kaldir,
    metni_hazirla,
    modeli_yukle,
    tahmin_et,
)


# ==================================================
# TEST ICIN SAHTE MODELLER
# ==================================================

class SahteVektorleyici:

    def transform(self, metinler):
        return metinler


class SahteModel:

    def __init__(self, olasilik):
        self.olasilik = olasilik

    def predict_proba(self, X):
        return np.array([
            [1 - self.olasilik, self.olasilik]
        ])


# ==================================================
# 1. METIN TEMIZLEME TESTLERI
# ==================================================

def test_temiz_metin_kucuk_harfe_cevirir():
    assert temiz_metin("HELLO WORLD") == "hello world"


def test_temiz_metin_html_etiketlerini_temizler():
    assert temiz_metin("<b>Hello</b> World") == "hello world"


def test_temiz_metin_noktalama_isaretlerini_temizler():
    assert temiz_metin("Hello, World!") == "hello world"


def test_temiz_metin_bosluklari_duzenler():
    assert temiz_metin("  Hello    World  ") == "hello world"


def test_temiz_metin_nan_degerinde_bos_doner():
    assert temiz_metin(float("nan")) == ""


def test_temiz_metin_bos_girdide_bos_doner():
    assert temiz_metin("") == ""


# ==================================================
# 2. DURDURMA KELIMESI TESTLERI
# ==================================================

def test_durdurma_kelimelerini_kaldirir():
    sonuc = durdurma_kelimelerini_kaldir(
        "this is a great opportunity"
    )

    assert sonuc == "great opportunity"


# ==================================================
# 3. METIN HAZIRLAMA TESTLERI
# ==================================================

def test_metni_hazirla():
    sonuc = metni_hazirla(
        "<b>THIS IS A GREAT JOB!</b>"
    )

    assert sonuc == "great job"


def test_metni_hazirla_bos_metin():
    assert metni_hazirla("") == ""


# ==================================================
# 4. TAHMIN SISTEMI TESTLERI
# ==================================================

def test_bos_metin_icin_tahmin_yapmaz():
    model = SahteModel(0.8)
    vektorleyici = SahteVektorleyici()

    sonuc = tahmin_et("", model, vektorleyici)

    assert sonuc is None


def test_sahte_ilan_tahmini():
    model = SahteModel(0.8)
    vektorleyici = SahteVektorleyici()

    sonuc = tahmin_et(
        "This is a fake job opportunity",
        model,
        vektorleyici
    )

    assert sonuc[0] == 1
    assert sonuc[1] == pytest.approx(0.8)


def test_gercek_ilan_tahmini():
    model = SahteModel(0.2)
    vektorleyici = SahteVektorleyici()

    sonuc = tahmin_et(
        "We are hiring a software engineer",
        model,
        vektorleyici
    )

    assert sonuc[0] == 0
    assert sonuc[1] == pytest.approx(0.2)


def test_tahmin_olasiligi_0_ile_1_arasindadir():
    model = SahteModel(0.65)
    vektorleyici = SahteVektorleyici()

    sonuc = tahmin_et(
        "Software engineer position",
        model,
        vektorleyici
    )

    assert 0 <= sonuc[1] <= 1


# ==================================================
# 5. GERCEK MODEL ENTEGRASYON TESTLERI
# ==================================================

def test_model_ve_vektorleyici_yuklenebilir():
    model, vektorleyici = modeli_yukle()

    assert model is not None
    assert vektorleyici is not None


def test_gercek_model_tahmin_uretebilir():
    model, vektorleyici = modeli_yukle()

    sonuc = tahmin_et(
        "We are looking for an experienced software engineer "
        "to join our professional development team.",
        model,
        vektorleyici
    )

    assert sonuc is not None
    assert sonuc[0] in [0, 1]
    assert 0 <= sonuc[1] <= 1


# ==================================================
# 6. HATA DURUMU TESTI
# ==================================================

def test_model_dosyalari_bulunamadiginda_hata_verir(monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(
        "src.prediction.MODEL_YOLU",
        Path("olmayan_model.joblib")
    )

    with pytest.raises(FileNotFoundError):
        modeli_yukle()


# ==================================================
# 7. FARKLI ILAN UZUNLUKLARI TESTLERI
# ==================================================

def test_kisa_ilan_metniyle_tahmin_yapabilir():
    model = SahteModel(0.7)
    vektorleyici = SahteVektorleyici()

    sonuc = tahmin_et(
        "Software engineer",
        model,
        vektorleyici
    )

    assert sonuc is not None
    assert sonuc[0] == 1


def test_uzun_ilan_metniyle_tahmin_yapabilir():
    model = SahteModel(0.3)
    vektorleyici = SahteVektorleyici()

    metin = "We are looking for a software engineer. " * 100

    sonuc = tahmin_et(
        metin,
        model,
        vektorleyici
    )

    assert sonuc is not None
    assert sonuc[0] == 0
    assert 0 <= sonuc[1] <= 1