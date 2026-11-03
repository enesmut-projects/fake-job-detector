# -*- coding: utf-8 -*-

import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    ConfusionMatrixDisplay,
)


# ==================================================
# 1. DOSYA YOLLARI VE AYARLAR
# ==================================================

PROJE_KLASORU = Path(__file__).resolve().parent.parent

VERI_KLASORU = PROJE_KLASORU / "data" / "processed"

SONUC_KLASORU = (
    PROJE_KLASORU / "reports" / "model_results"
)

SONUC_KLASORU.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ==================================================
# 2. VERILERI YUKLE
# ==================================================

X_train = load_npz(
    VERI_KLASORU / "X_train_tfidf.npz"
)

X_test = load_npz(
    VERI_KLASORU / "X_test_tfidf.npz"
)

bolunme = pd.read_csv(
    VERI_KLASORU / "veri_bolunmesi.csv"
)

y_train = bolunme.loc[
    bolunme["bolum"] == "egitim",
    "fraudulent"
].astype(int).to_numpy()

y_test = bolunme.loc[
    bolunme["bolum"] == "test",
    "fraudulent"
].astype(int).to_numpy()


assert X_train.shape[0] == len(y_train), (
    "Egitim verisi ile etiket sayisi uyusmuyor."
)

assert X_test.shape[0] == len(y_test), (
    "Test verisi ile etiket sayisi uyusmuyor."
)

print("=" * 65)
print("RANDOM FOREST MODEL CALISMASI")
print("=" * 65)

print("\nEgitim matrisi:", X_train.shape)
print("Test matrisi:", X_test.shape)


# ==================================================
# 3. METRIK HESAPLAMA FONKSIYONU
# ==================================================

def metrik_hesapla(y_gercek, y_tahmin, y_skor):

    return {
        "Accuracy": accuracy_score(y_gercek, y_tahmin),

        "Precision": precision_score(
            y_gercek,
            y_tahmin,
            zero_division=0
        ),

        "Recall": recall_score(
            y_gercek,
            y_tahmin,
            zero_division=0
        ),

        "F1-score": f1_score(
            y_gercek,
            y_tahmin,
            zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y_gercek,
            y_skor
        )
    }


# ==================================================
# 4. TEMEL RANDOM FOREST MODELI
# ==================================================

print("\n[1/6] Temel Random Forest modeli egitiliyor...")

temel_model = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

baslangic = time.perf_counter()

temel_model.fit(X_train, y_train)

temel_egitim_suresi = time.perf_counter() - baslangic

temel_tahmin = temel_model.predict(X_test)

temel_skor = temel_model.predict_proba(X_test)[:, 1]

temel_sonuc = metrik_hesapla(
    y_test,
    temel_tahmin,
    temel_skor
)

print(
    "Temel model egitim suresi:",
    round(temel_egitim_suresi, 4),
    "sn"
)


# ==================================================
# 5. HIPERPARAMETRE OPTIMIZASYONU
# ==================================================

print("\n[2/6] Hiperparametre optimizasyonu basliyor...")

parametreler = {
    "n_estimators": [100, 200],
    "max_depth": [None, 40],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

arama_modeli = RandomForestClassifier(
    random_state=RANDOM_STATE,
    n_jobs=1
)

arama = GridSearchCV(
    estimator=arama_modeli,
    param_grid=parametreler,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=True,
    return_train_score=True,
    verbose=1
)

baslangic = time.perf_counter()

arama.fit(X_train, y_train)

optimizasyon_suresi = time.perf_counter() - baslangic

en_iyi_model = arama.best_estimator_

print("\nOptimizasyon tamamlandi.")
print(
    "Optimizasyon suresi:",
    round(optimizasyon_suresi, 4),
    "sn"
)


# ==================================================
# 6. EN IYI PARAMETRELER VE CV SONUCLARI
# ==================================================

print("\n[3/6] Optimizasyon sonuclari hazirlaniyor...")

print("\nEn iyi parametreler:")
print(arama.best_params_)

print(
    "\nEn iyi 5 katli CV F1 skoru:",
    round(arama.best_score_, 4)
)

cv_sonuclari = pd.DataFrame(arama.cv_results_)

parametre_tablosu = cv_sonuclari[
    [
        "param_n_estimators",
        "param_max_depth",
        "param_min_samples_split",
        "param_min_samples_leaf",
        "mean_test_score",
        "std_test_score"
    ]
].copy()

parametre_tablosu.columns = [
    "n_estimators",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "CV_F1_Ortalamasi",
    "CV_F1_Standart_Sapma"
]

parametre_tablosu = parametre_tablosu.sort_values(
    "CV_F1_Ortalamasi",
    ascending=False
).reset_index(drop=True)

parametre_tablosu.to_csv(
    SONUC_KLASORU / "rf_parametre_denemeleri.csv",
    index=False,
    sep=";",
    encoding="utf-8-sig"
)


# ==================================================
# 7. OPTIMIZE EDILMIS MODELIN TEST PERFORMANSI
# ==================================================

print("\n[4/6] Optimize edilmis model test ediliyor...")

y_pred = en_iyi_model.predict(X_test)

y_skor = en_iyi_model.predict_proba(X_test)[:, 1]

iyilestirilmis_sonuc = metrik_hesapla(
    y_test,
    y_pred,
    y_skor
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)


# ==================================================
# 8. TEMEL MODEL - OPTIMIZE MODEL KARSILASTIRMASI
# ==================================================

karsilastirma = pd.DataFrame({

    "Metrik": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC"
    ],

    "Temel_Random_Forest": [
        temel_sonuc[m]
        for m in [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC"
        ]
    ],

    "Optimize_Random_Forest": [
        iyilestirilmis_sonuc[m]
        for m in [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "ROC-AUC"
        ]
    ]
})

karsilastirma["Fark"] = (
    karsilastirma["Optimize_Random_Forest"]
    - karsilastirma["Temel_Random_Forest"]
)

karsilastirma = karsilastirma.round(4)

karsilastirma.to_csv(
    SONUC_KLASORU / "rf_model_karsilastirma.csv",
    index=False,
    sep=";",
    encoding="utf-8-sig"
)


# ==================================================
# 9. PERFORMANS METRIKLERI
# ==================================================

metrikler = pd.DataFrame({

    "Metrik": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "Egitim ilan sayisi",
        "Test ilan sayisi"
    ],

    "Temel_Model": [
        temel_sonuc["Accuracy"],
        temel_sonuc["Precision"],
        temel_sonuc["Recall"],
        temel_sonuc["F1-score"],
        temel_sonuc["ROC-AUC"],
        len(y_train),
        len(y_test)
    ],

    "Optimize_Model": [
        iyilestirilmis_sonuc["Accuracy"],
        iyilestirilmis_sonuc["Precision"],
        iyilestirilmis_sonuc["Recall"],
        iyilestirilmis_sonuc["F1-score"],
        iyilestirilmis_sonuc["ROC-AUC"],
        len(y_train),
        len(y_test)
    ]
})

metrikler.to_csv(
    SONUC_KLASORU / "rf_performans_metrikleri.csv",
    index=False,
    sep=";",
    encoding="utf-8-sig"
)


# ==================================================
# 10. HATA MATRISI VE SINIFLANDIRMA RAPORU
# ==================================================

hata_matrisi = pd.DataFrame(
    cm,
    index=["Gercek ilan (0)", "Sahte ilan (1)"],
    columns=[
        "Gercek tahmini (0)",
        "Sahte tahmini (1)"
    ]
)

hata_matrisi.index.name = "Gercek sinif"

hata_matrisi.to_csv(
    SONUC_KLASORU / "rf_hata_matrisi_tablo.csv",
    sep=";",
    encoding="utf-8-sig"
)

rapor_df = pd.DataFrame(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Gercek ilan", "Sahte ilan"],
        output_dict=True,
        zero_division=0
    )
).transpose()

rapor_df.to_csv(
    SONUC_KLASORU / "rf_siniflandirma_raporu.csv",
    sep=";",
    encoding="utf-8-sig"
)


# ==================================================
# 11. TEST TAHMINLERI
# ==================================================

tahminler = pd.DataFrame({

    "Gercek_etiket": y_test,

    "Temel_Model_Tahmini": temel_tahmin,

    "Optimize_Model_Tahmini": y_pred,

    "Sahte_ilan_olasiligi": y_skor,

    "Sonuc": [
        "Dogru" if gercek == tahmin else "Yanlis"
        for gercek, tahmin in zip(y_test, y_pred)
    ]
})

tahminler.to_csv(
    SONUC_KLASORU / "rf_tahminler.csv",
    index=False,
    sep=";",
    encoding="utf-8-sig"
)


# ==================================================
# 12. GORSEL 1: CONFUSION MATRIX
# ==================================================

print("\n[5/6] Grafikler olusturuluyor...")

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Gercek ilan", "Sahte ilan"]
).plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

ax.set_title("Random Forest - Confusion Matrix")
ax.set_xlabel("Tahmin edilen sinif")
ax.set_ylabel("Gercek sinif")

fig.tight_layout()

fig.savefig(
    SONUC_KLASORU / "rf_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 13. GORSEL 2: PERFORMANS GRAFIGI
# ==================================================

isimler = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]

degerler = [
    iyilestirilmis_sonuc[m]
    for m in isimler
]

fig, ax = plt.subplots(figsize=(8, 5))

cubuklar = ax.bar(isimler, degerler)

ax.set_title("Random Forest - Performans Metrikleri")
ax.set_ylabel("Skor")
ax.set_ylim(0, 1.10)
ax.grid(axis="y", alpha=0.3)

for cubuk, deger in zip(cubuklar, degerler):
    ax.text(
        cubuk.get_x() + cubuk.get_width() / 2,
        deger + 0.02,
        f"{deger:.3f}",
        ha="center",
        va="bottom"
    )

fig.tight_layout()

fig.savefig(
    SONUC_KLASORU / "rf_performans_grafigi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 14. GORSEL 3: ROC EGRISI
# ==================================================

fpr, tpr, _ = roc_curve(y_test, y_skor)

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {iyilestirilmis_sonuc['ROC-AUC']:.4f})"
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Rastgele tahmin"
)

ax.set_title("Random Forest - ROC Egrisi")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    SONUC_KLASORU / "rf_roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 15. GORSEL 4: TEMEL VE OPTIMIZE MODEL KARSILASTIRMASI
# ==================================================

karsilastirma_isimleri = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC"
]

x = np.arange(len(karsilastirma_isimleri))
genislik = 0.35

temel_degerler = [
    temel_sonuc[m]
    for m in karsilastirma_isimleri
]

optimize_degerler = [
    iyilestirilmis_sonuc[m]
    for m in karsilastirma_isimleri
]

fig, ax = plt.subplots(figsize=(10, 6))

b1 = ax.bar(
    x - genislik / 2,
    temel_degerler,
    genislik,
    label="Temel Random Forest"
)

b2 = ax.bar(
    x + genislik / 2,
    optimize_degerler,
    genislik,
    label="Optimize Random Forest"
)

for grup in (b1, b2):
    for cubuk in grup:
        ax.text(
            cubuk.get_x() + cubuk.get_width() / 2,
            cubuk.get_height() + 0.01,
            f"{cubuk.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

ax.set_xticks(x)
ax.set_xticklabels(karsilastirma_isimleri)
ax.set_ylim(0, 1.10)
ax.set_ylabel("Skor")
ax.set_title(
    "Temel ve Optimize Edilmis Random Forest Model Karsilastirmasi"
)
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    SONUC_KLASORU / "rf_model_karsilastirma.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 16. MODEL EGITIM SURELERI
# ==================================================

sure_tablo = pd.DataFrame({

    "Islem": [
        "Temel model egitimi",
        "GridSearchCV optimizasyonu"
    ],

    "Sure_saniye": [
        temel_egitim_suresi,
        optimizasyon_suresi
    ]
})

sure_tablo.to_csv(
    SONUC_KLASORU / "rf_egitim_sureleri.csv",
    index=False,
    sep=";",
    encoding="utf-8-sig"
)


# ==================================================
# 17. MODELI KAYDET
# ==================================================

joblib.dump(
    en_iyi_model,
    SONUC_KLASORU / "random_forest_model.joblib"
)


# ==================================================
# 18. SONUC OZETI
# ==================================================

ozet = f"""
RANDOM FOREST MODEL SONUCLARI

Egitim ilan sayisi: {len(y_train)}
Test ilan sayisi: {len(y_test)}

--------------------------------------------------
TEMEL RANDOM FOREST
--------------------------------------------------

Accuracy: {temel_sonuc['Accuracy']:.4f}
Precision: {temel_sonuc['Precision']:.4f}
Recall: {temel_sonuc['Recall']:.4f}
F1-score: {temel_sonuc['F1-score']:.4f}
ROC-AUC: {temel_sonuc['ROC-AUC']:.4f}

Egitim suresi: {temel_egitim_suresi:.4f} saniye

--------------------------------------------------
OPTIMIZE RANDOM FOREST
--------------------------------------------------

Accuracy: {iyilestirilmis_sonuc['Accuracy']:.4f}
Precision: {iyilestirilmis_sonuc['Precision']:.4f}
Recall: {iyilestirilmis_sonuc['Recall']:.4f}
F1-score: {iyilestirilmis_sonuc['F1-score']:.4f}
ROC-AUC: {iyilestirilmis_sonuc['ROC-AUC']:.4f}

En iyi parametreler:
{arama.best_params_}

5 katli CV F1: {arama.best_score_:.4f}

Optimizasyon suresi: {optimizasyon_suresi:.4f} saniye

--------------------------------------------------
HATA MATRISI
--------------------------------------------------

{cm}

--------------------------------------------------
MODEL KARSILASTIRMASI
--------------------------------------------------

{karsilastirma.to_string(index=False)}

--------------------------------------------------
"""

(
    SONUC_KLASORU / "random_forest_sonuclari.txt"
).write_text(
    ozet,
    encoding="utf-8"
)


# ==================================================
# 19. TERMINAL SONUCLARI
# ==================================================

print("\n" + "=" * 65)
print("RANDOM FOREST SONUCLARI")
print("=" * 65)

print("\nTemel model:")
for metrik, deger in temel_sonuc.items():
    print(f"{metrik}: {deger:.4f}")

print("\nOptimize model:")
for metrik, deger in iyilestirilmis_sonuc.items():
    print(f"{metrik}: {deger:.4f}")

print("\nEn iyi parametreler:")
print(arama.best_params_)

print("\nModel karsilastirmasi:")
print(karsilastirma.to_string(index=False))

print("\nEgitim suresi:", round(temel_egitim_suresi, 4), "sn")
print("Optimizasyon suresi:", round(optimizasyon_suresi, 4), "sn")

print("\nHata matrisi:")
print(cm)

print("\nTum dosyalar kaydedildi:")
print(SONUC_KLASORU)

print("\nIslem basariyla tamamlandi.")