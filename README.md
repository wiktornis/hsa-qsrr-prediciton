# logKHSA - aplikacja predykcyjna (consensus QSRR)

Aplikacja Streamlit przewidująca **logKHSA**, logarytm stałej wiązania z albuminą
ludzką wyznaczanej chromatograficznie. Model to **learned consensus** sześciu
members: po jednym najlepszym modelu z każdego bloku reprezentacji (B–F) plus
grafowa sieć GIN.

| member | reprezentacja | waga uczona |
|---|---|---|
| B_rdkit2d \| CatBoost | 217 deskryptorów 2D RDKit | 0,330 |
| C_mordred \| LightGBM | 1166 deskryptorów 2D Mordreda | 0,143 |
| D_ecfp4c \| LightGBM | ECFP4 (zliczenia, 2048) | 0,000 |
| E_fcfp4c \| CatBoost | FCFP4 (zliczenia, 2048) | 0,095 |
| F_ap_tt \| CatBoost | atom pairs + torsions (4096) | 0,000 |
| G_gin \| ensemble5 | graf cząsteczki, 5 modeli GIN | 0,433 |

Wagi wyznaczono metodą SLSQP (nieujemne, suma 1) wyłącznie na predykcjach
out-of-fold zbioru modelowania. Zbiór testowy i zewnętrzny nie brały udziału ani
w wyborze members, ani w uczeniu wag.

**Walidacja:** nested 5×5 CV z GroupKFold po szkieletach Bemis-Murcko
R² 0,792 / RMSE 0,392 · hold-out test (167) R² 0,806 / RMSE 0,282 ·
walidacja zewnętrzna, podział czasowy (163) R² 0,751 / RMSE 0,276.

## Struktura repozytorium

```
app.py                              interfejs Streamlit
hsa_predict.py                      rdzeń: SMILES -> cechy -> 6 predykcji -> consensus
requirements.txt                    zależności (torch w wersji CPU)
.streamlit/config.toml              motyw
models/
  HSA_logKHSA_consensus/            bundle modelu (ok. 5 MB)
    meta.json                       opis modelu, wagi, metryki, wersje bibliotek
    ad.json                         próg domeny stosowalności
    hsa_preprocess.py               klasa preprocesora - wymagana przez pickle
    members/*.joblib                5 dofitowanych pipeline'ów
    gin/final_inner{1..5}.model     checkpointy GIN
    features/*.json                 nazwy i kolejność cech każdego bloku
    reference.csv                   zbiór odniesienia (nazwy, SMILES, zmierzone wartości)
    reference_fp.npz                fingerprinty treningu do liczenia Tanimoto
    tsne.csv                        współrzędne t-SNE (opcjonalne)
```

Bundle powstaje chunkiem 1 w notebooku `HSA_QSRR_code.ipynb`. Model nie jest
trenowany w aplikacji — jest tylko wczytywany.

## Uruchomienie lokalne

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
streamlit run app.py
```

## Wdrożenie na Streamlit Community Cloud

1. Wypchnij repozytorium na GitHuba (bundle waży ok. 5 MB, `git-lfs` nie jest potrzebny).
2. Na share.streamlit.io wskaż repozytorium, gałąź i `app.py`.
3. Pierwsze uruchomienie buduje środowisko kilka minut, głównie z powodu torcha.

`requirements.txt` zawiera `--extra-index-url https://download.pytorch.org/whl/cpu`
i `torch==2.15.0+cpu`. Bez tego pip ściągnąłby wersję z CUDA (kilka GB), która nie
zmieści się w limitach Streamlit Cloud. Jeśli aplikacja mimo to przekroczy limit
pamięci darmowego planu (1 GB), alternatywą bez zmian w kodzie jest Hugging Face
Spaces z SDK Streamlit.

## Dodanie drugiego endpointu

Słownik `ENDPOINTS` na górze `app.py` mapuje nazwę endpointu na katalog bundla.
Dołożenie kolejnego modelu (np. CHI IAM) to jeden wpis i jeden katalog w `models/` —
reszta aplikacji pozostaje bez zmian.

## Zastrzeżenia

- Flaga domeny stosowalności opiera się na maksymalnym podobieństwie Tanimoto
  (ECFP4) do zbioru treningowego. Próg 0,2265 to piąty percentyl tego rozkładu dla
  zbioru testowego. Dla cząsteczek poniżej progu błąd bywa wyraźnie większy.
- `member_SD` to rozrzut predykcji sześciu members. Na zbiorach hold-out koreluje
  z błędem słabo (Spearman 0,13), więc nie jest przedziałem ufności.
- Przeliczenie logKHSA na %HSA pochodzi z dopasowania kwadratowego do logitu %HSA
  na danych GUMed (RMSE 0,043 jednostki log) i ma własną niepewność. Wartości
  powyżej 99,5% nie są podawane, bo logit tam eksploduje.
- Model przewiduje wartość chromatograficzną, nie wynik pomiaru biologicznego.
