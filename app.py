"""Aplikacja predykcyjna logKHSA - learned consensus (best-1-per-block B-F + GIN).

Uruchomienie lokalne:
    streamlit run app.py

Model nie jest tu trenowany. Wszystko jest wczytywane z katalogu bundla
w models/, zbudowanego chunkiem 1 w notebooku.
"""

import io
import os

import numpy as np
import pandas as pd
import streamlit as st

import hsa_predict as hp

# --- konfiguracja -------------------------------------------------------------
# Rejestr endpointow. Dolozenie drugiego modelu (np. CHI IAM) to jeden wpis
# i katalog bundla w models/ - reszta aplikacji sie nie zmienia.
ENDPOINTS = {
    "logKHSA (wiazanie z albumina)": dict(
        bundle="models/HSA_logKHSA_consensus",
        unit="jednostki log",
        show_percent_hsa=True,
    ),
    # "CHI IAM": dict(bundle="models/CHI_IAM_consensus", unit="min", show_percent_hsa=False),
}

# Przeliczenie logKHSA -> %HSA. Dopasowanie kwadratowe na 1966 parach z danych
# GUMed: logKHSA = -0.09149*t^2 + 1.01281*t + 0.03496, gdzie t = log10(%HSA/(100-%HSA)),
# RMSE 0.043 jednostki log. Odwrotna sigmoida (%HSA = 100*10^logK/(1+10^logK))
# NIE odtwarza tych danych, dlatego odwracamy wlasnie to dopasowanie.
LOGIT_FIT = (-0.09149, 1.01281, 0.03496)
PERCENT_CAP = 99.5      # powyzej logit eksploduje, nie podajemy wiekszych wartosci

ERROR_BAND = 0.28       # RMSE na zbiorze test, do pokazania jako typowy blad

st.set_page_config(page_title="logKHSA - consensus QSRR", page_icon="🧪", layout="wide")


# --- pomocnicze ---------------------------------------------------------------
@st.cache_resource(show_spinner="Wczytuje model...")
def get_bundle(path):
    return hp.load_bundle(path)


@st.cache_data(show_spinner=False)
def get_tsne(path):
    csv = os.path.join(path, "tsne.csv")
    return pd.read_csv(csv) if os.path.isfile(csv) else None


def logk_to_percent(logk):
    """logKHSA -> %HSA przez odwrocenie dopasowania kwadratowego logitu."""
    a, b, c = LOGIT_FIT
    out = np.full(np.shape(logk), np.nan, dtype=float)
    for i, v in np.ndenumerate(np.asarray(logk, dtype=float)):
        if not np.isfinite(v):
            continue
        roots = [r.real for r in np.roots([a, b, c - v])
                 if abs(r.imag) < 1e-9 and -3.0 < r.real < 5.0]
        if not roots:
            continue
        t = min(roots)
        out[i] = min(100.0 * 10 ** t / (1 + 10 ** t), PERCENT_CAP)
    return out


def domain_badge(in_domain, tc):
    if not np.isfinite(tc):
        return "nie policzono"
    return (f"w domenie (max Tc = {tc:.2f})" if in_domain
            else f"POZA domena (max Tc = {tc:.2f})")


def to_excel(frame):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="predykcje", index=False)
    return buffer.getvalue()


# --- wybor modelu i panel boczny ---------------------------------------------
endpoint_name = st.sidebar.selectbox("Endpoint", list(ENDPOINTS))
cfg = ENDPOINTS[endpoint_name]
bundle = get_bundle(cfg["bundle"])
meta = bundle["meta"]

variant_label = st.sidebar.radio(
    "Wariant consensusu", ["learned (model glowny)", "equal (wagi rowne)"],
    help="Learned to wagi uczone w walidacji krzyzowej, raportowane jako model finalny. "
         "Equal to prosta srednia szesciu members, pokazywana dla porownania.")
variant = "learned" if variant_label.startswith("learned") else "equal"

st.sidebar.markdown("### Model")
st.sidebar.markdown(
    f"**{meta['endpoint']}** ({meta['unit']})  \n"
    f"{meta['strategy']}  \n"
    f"zbudowany {meta['created']}")

weights = bundle["w_learned"] if variant == "learned" else bundle["w_equal"]
st.sidebar.dataframe(
    pd.DataFrame({"member": bundle["labels"], "waga": np.round(weights, 4)}),
    hide_index=True, width="stretch")

st.sidebar.markdown("### Walidacja")
pub = meta["metrics_published"]
st.sidebar.dataframe(pd.DataFrame([
    dict(zbior="nested 5x5 CV", n=pub["nested_cv_learned"]["n"],
         R2=pub["nested_cv_learned"]["R2"], RMSE=pub["nested_cv_learned"]["RMSE"]),
    dict(zbior="test (hold-out)", n=pub["test_learned"]["n"],
         R2=pub["test_learned"]["R2"], RMSE=pub["test_learned"]["RMSE"]),
    dict(zbior="external (time split)", n=pub["external_learned"]["n"],
         R2=pub["external_learned"]["R2"], RMSE=pub["external_learned"]["RMSE"]),
]), hide_index=True, width="stretch")
st.sidebar.caption(
    f"Podzial: {meta['split']['scheme']}. "
    f"Domena stosowalnosci: {meta['applicability_domain']['metric']}, "
    f"prog {meta['applicability_domain']['threshold']}.")


# --- naglowek -----------------------------------------------------------------
st.title("Predykcja logKHSA")
st.markdown(
    "Model konsensusowy przewidujacy **logKHSA** - logarytm stalej wiazania z albumina "
    "ludzka, wyznaczanej chromatograficznie na kolumnie HSA. Consensus szesciu modeli "
    "zbudowanych na roznych reprezentacjach czasteczki: deskryptory 2D RDKit i Mordreda, "
    "trzy rodziny fingerprintow oraz grafowa siec neuronowa GIN.")


tab_single, tab_batch, tab_space, tab_about = st.tabs(
    ["Jeden zwiazek", "Lista zwiazkow", "Przestrzen chemiczna", "O modelu"])


# --- jeden zwiazek ------------------------------------------------------------
with tab_single:
    col_in, col_out = st.columns([3, 2])
    with col_in:
        smiles = st.text_input("SMILES", value="CC(C)Cc1ccc(cc1)C(C)C(=O)O",
                               help="Jedna struktura. Sole sa redukowane do formy "
                                    "macierzystej tam, gdzie tak liczono cechy w treningu.")
        run = st.button("Przewiduj", type="primary")

    if run and smiles.strip():
        with st.spinner("Licze deskryptory i predykcje..."):
            res = hp.predict([smiles], bundle, variant=variant).iloc[0]

        if not res["parsowanie_OK"]:
            st.error("RDKit nie odczytal tego SMILES. Sprawdz zapis struktury.")
        else:
            with col_out:
                st.metric(f"logKHSA ({variant})", f"{res['logKHSA_predicted']:.2f}",
                          help=f"Typowy blad modelu na zbiorze testowym: "
                               f"RMSE {ERROR_BAND:.2f} jednostki log.")
                if cfg["show_percent_hsa"]:
                    pct = float(logk_to_percent([res["logKHSA_predicted"]])[0])
                    st.metric("odpowiada %HSA", f"{pct:.1f} %",
                              help="Przeliczenie z dopasowania logKHSA do logitu %HSA "
                                   "na danych GUMed. Ma wlasna niepewnosc, nie jest "
                                   "to wartosc zmierzona.")

            in_ad = bool(res["w_domenie"])
            (st.success if in_ad else st.warning)(
                "Domena stosowalnosci: " + domain_badge(in_ad, res["max_Tanimoto_do_treningu"]))
            if not in_ad:
                st.caption(
                    "Zwiazek jest mniej podobny do zbioru treningowego niz 95% zwiazkow "
                    "testowych. Predykcja jest nadal podawana, ale jej blad bywa wtedy "
                    "wyraznie wiekszy.")

            st.markdown(
                f"Najbardziej podobny zwiazek treningowy: "
                f"**{res['najblizszy_zwiazek_treningowy']}** "
                f"(Tanimoto {res['max_Tanimoto_do_treningu']:.2f}, "
                f"zmierzone logKHSA {res['logKHSA_najblizszego']:.2f})")

            members = pd.DataFrame({
                "member": bundle["labels"],
                "predykcja": [float(res["pred_" + l]) for l in bundle["labels"]],
                "waga": np.round(weights, 4)})
            st.markdown(
                f"#### Predykcje poszczegolnych members  \n"
                f"Rozrzut miedzy nimi (member_SD) = **{res['member_SD']:.2f}**. "
                f"To miara niezgody reprezentacji, nie przedzial ufnosci: na zbiorach "
                f"hold-out koreluje z bledem slabo (Spearman 0,13), wiec o wiarygodnosci "
                f"predykcji lepiej mowi podobienstwo Tanimoto powyzej.")
            st.bar_chart(members.set_index("member")["predykcja"])
            st.dataframe(members, hide_index=True, width="stretch")
            if variant == "learned":
                st.caption("Przy wagach uczonych D_ecfp4c i F_ap_tt maja wage 0, wiec nie "
                           "wplywaja na predykcje - sa liczone tylko dla rozrzutu.")


# --- lista zwiazkow -----------------------------------------------------------
with tab_batch:
    st.markdown("Wklej SMILES, po jednym w wierszu, albo wczytaj plik z kolumna SMILES.")
    col_a, col_b = st.columns(2)
    with col_a:
        text = st.text_area("SMILES", height=200,
                            placeholder="CC(=O)Oc1ccccc1C(=O)O\nCN1C(=O)N(C)c2ncn(C)c2C1=O")
    with col_b:
        upload = st.file_uploader("albo plik .csv / .xlsx", type=["csv", "xlsx"])
        smiles_col = st.text_input("nazwa kolumny ze SMILES", value="SMILES")

    queries, extra = [], None
    if upload is not None:
        frame = (pd.read_csv(upload) if upload.name.lower().endswith(".csv")
                 else pd.read_excel(upload))
        if smiles_col not in frame.columns:
            st.error(f"Plik nie ma kolumny {smiles_col!r}. Kolumny: {list(frame.columns)}")
        else:
            queries = frame[smiles_col].astype(str).tolist()
            extra = frame.drop(columns=[smiles_col])
    elif text.strip():
        queries = [line.strip() for line in text.splitlines() if line.strip()]

    if queries and st.button("Przewiduj liste", type="primary"):
        st.caption(f"{len(queries)} struktur, okolo 0,1 s na zwiazek.")
        progress = st.progress(0.0)
        parts, step = [], 50
        for start in range(0, len(queries), step):
            parts.append(hp.predict(queries[start:start + step], bundle, variant=variant))
            progress.progress(min(1.0, (start + step) / len(queries)))
        out = pd.concat(parts, ignore_index=True)
        progress.empty()

        if cfg["show_percent_hsa"]:
            out.insert(2, "%HSA_przeliczone",
                       np.round(logk_to_percent(out["logKHSA_predicted"].to_numpy()), 1))
        if extra is not None and len(extra) == len(out):
            out = pd.concat([extra.reset_index(drop=True), out], axis=1)

        bad = int((~out["parsowanie_OK"]).sum())
        if bad:
            st.warning(f"{bad} struktur nie zostalo odczytanych przez RDKita - "
                       f"maja puste predykcje.")
        st.success(f"Gotowe. W domenie stosowalnosci: {int(out['w_domenie'].sum())} "
                   f"z {len(out)}.")
        st.dataframe(out, width="stretch")
        st.download_button("Pobierz wyniki (.xlsx)", to_excel(out),
                           file_name="predykcje_logKHSA.xlsx",
                           mime="application/vnd.openxmlformats-officedocument."
                                "spreadsheetml.sheet")


# --- przestrzen chemiczna -----------------------------------------------------
with tab_space:
    tsne = get_tsne(cfg["bundle"])
    if tsne is None:
        st.info("Ten bundle nie zawiera pliku tsne.csv, wiec mapa przestrzeni chemicznej "
                "jest wylaczona.")
    else:
        st.markdown(
            "t-SNE na fingerprintach ECFP4, odleglosc Tanimoto - ten sam rzut, co na "
            "rycinie w manuskrypcie. Nowej czasteczki nie da sie wrzucic na gotowy rzut "
            "t-SNE, dlatego zaznaczamy pozycje jej **najbardziej podobnego** zwiazka "
            "treningowego.")
        probe = st.text_input("SMILES do zaznaczenia (opcjonalnie)", value="")
        chart = tsne.copy()
        chart["rola"] = chart.get("zbior", "zbior modelowania")
        if probe.strip():
            mols = [hp.parse_mol(probe)]
            if mols[0] is None:
                st.error("Nie udalo sie odczytac tego SMILES.")
            else:
                tc, nearest, nearest_obs = hp.max_tanimoto(mols, bundle)
                hit = chart.index[chart.get("Name", pd.Series(dtype=str)) == nearest[0]]
                st.markdown(f"Najblizszy zwiazek: **{nearest[0]}** "
                            f"(Tanimoto {tc[0]:.2f}, logKHSA {nearest_obs[0]:.2f})")
                if len(hit):
                    chart.loc[hit, "rola"] = "najblizszy sasiad"
        st.scatter_chart(chart, x="tSNE1", y="tSNE2", color="rola", height=600)


# --- o modelu -----------------------------------------------------------------
with tab_about:
    st.markdown(f"""
### Jak zbudowany jest model

Consensus sklada sie z szesciu members, po jednym najlepszym modelu z kazdego bloku
reprezentacji, plus grafowa siec GIN:

| member | reprezentacja | waga uczona |
|---|---|---|
| B_rdkit2d \\| CatBoost | 217 deskryptorow 2D RDKit | 0,330 |
| C_mordred \\| LightGBM | 1166 deskryptorow 2D Mordreda | 0,143 |
| D_ecfp4c \\| LightGBM | ECFP4, zliczenia, 2048 bitow | 0,000 |
| E_fcfp4c \\| CatBoost | FCFP4, zliczenia, 2048 bitow | 0,095 |
| F_ap_tt \\| CatBoost | atom pairs + torsions, 4096 | 0,000 |
| G_gin \\| ensemble5 | graf czasteczki, 5 modeli GIN | 0,433 |

Wagi wyznaczono metoda SLSQP z ograniczeniami: nieujemne i sumujace sie do jednosci,
wylacznie na predykcjach out-of-fold ze zbioru modelowania. Zbior testowy i zewnetrzny
nie bral udzialu ani w wyborze members, ani w uczeniu wag.

### Walidacja

- **Wewnetrzna**: zagniezdzona walidacja krzyzowa 5x5 z GroupKFold po szkieletach
  Bemis-Murcko (liczonych bez stereochemii), R2 {pub['nested_cv_learned']['R2']},
  RMSE {pub['nested_cv_learned']['RMSE']}.
- **Zbior testowy** ({pub['test_learned']['n']} zwiazkow): R2 {pub['test_learned']['R2']},
  RMSE {pub['test_learned']['RMSE']}. Zaden szkielet z testu nie wystepuje w treningu.
- **Walidacja zewnetrzna** ({pub['external_learned']['n']} zwiazkow, podzial czasowy):
  R2 {pub['external_learned']['R2']}, RMSE {pub['external_learned']['RMSE']}.

### Jak czytac wynik

Typowy blad predykcji to okolo {ERROR_BAND:.2f} jednostki log. Flaga domeny stosowalnosci
opiera sie na maksymalnym podobienstwie Tanimoto do zbioru treningowego; prog
{meta['applicability_domain']['threshold']} to piaty percentyl tego rozkladu dla zbioru
testowego. Dla zwiazkow ponizej progu blad bywa wyraznie wiekszy, a model nie jest
przewidziany do struktur odleglych od przestrzeni chemicznej treningu.

`member_SD` to rozrzut predykcji szesciu members. Pokazuje, na ile zgadzaja sie rozne
reprezentacje czasteczki, ale nie jest przedzialem ufnosci - na zbiorach hold-out
koreluje z bledem slabo.

### Wersje bibliotek, na ktorych zbudowano model
""")
    st.dataframe(pd.DataFrame(sorted(meta["versions"].items()),
                              columns=["pakiet", "wersja"]),
                 hide_index=True, width="stretch")
