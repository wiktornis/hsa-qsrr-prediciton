import io
import os
import pandas as pd
import streamlit as st

import hashlib
from rdkit import Chem

from iam_core import draw
from iam_core import predict as ip
from iam_core.units import percent_hsa

from space_view import render as render_chemical_space

APP_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_DIR = os.path.join(APP_DIR, "models", "HSA_logKHSA_consensus_v2")
#  Shown to the user instead of BUNDLE_DIR, so no local path from the machine the
#  app happens to run on ever appears on screen or in the deployment log.
BUNDLE_DISPLAY = os.path.relpath(BUNDLE_DIR, APP_DIR)


def tidy_path(text):
    """Strips the install directory out of a message."""
    return str(text).replace(APP_DIR + os.sep, "").replace(APP_DIR, ".")

EDITOR_WIDTH = 1200
EDITOR_HEIGHT = 800

SPREAD_COLUMN = "member_SD"

#  Percent bound is the same number in a scale clinicians read without effort.
#  It is a unit conversion of the prediction, not a second model, so it is
#  shown next to it rather than on its own.
SHOW_PERCENT_HSA = True

#  Mahalanobis distance stays out of the results table: the similarity
#  percentile is what a reader acts on, and two domain numbers side by side
#  invite reading them as a verdict. It is still in the downloaded file, in
#  AD_note, and in the chemical-space section. Set True to put it back.
SHOW_MAHALANOBIS = False
FLAG_LABEL = {
    "measured": "already measured",
    "predicted": "predicted",
    "invalid": "unparseable",
}

st.set_page_config(page_title="logKHSA predictor", layout="wide")


@st.cache_resource(show_spinner="Loading the consensus model...")
def load():
    return ip.load_bundle(BUNDLE_DIR)


@st.cache_data(show_spinner=False)
def run(smiles_tuple):
    return ip.predict(list(smiles_tuple), load())


@st.cache_data(show_spinner=False)
def structures(smiles_tuple):
    return [draw.mol_png(s, scale=2) for s in smiles_tuple]


def guess_column(columns, keys):
    lower = {c.lower(): c for c in columns}
    for key in keys:
        if key in lower:
            return lower[key]
    for column in columns:
        if any(key in column.lower() for key in keys):
            return column
    return None


def set_input(names, smiles):
    st.session_state["input"] = pd.DataFrame({"Name": list(names), "SMILES": list(smiles)})


try:
    bundle = load()
except Exception as exc:                                        # noqa: BLE001
    st.error(f"Could not load the model bundle from `{BUNDLE_DISPLAY}`.\n\n"
             f"{tidy_path(exc)}")
    st.info("Export the bundle from the consensus script and copy it into "
            "`models/HSA_logKHSA_consensus_v2`.")
    st.stop()

meta = bundle["meta"]
pred_col = meta["prediction_column"]


st.title("logKHSA predictor")
st.caption("Binding to human serum albumin, measured chromatographically on an "
           "immobilised HSA column and predicted from structure by a weighted "
           "consensus of gradient-boosting models and a graph neural network, "
           "with an applicability-domain check on every compound.")

#  One thing this app does: turn a structure into a number. The compounds
#  that were measured are in the manuscript and its supplement, so the app
#  does not double as a catalogue of them.
tab_draw, tab_text, tab_file = st.tabs(
    ["Draw a structure", "Type SMILES", "Upload a file"])

with tab_draw:
    try:
        from streamlit_ketcher import st_ketcher
    except ImportError:
        st.info("Install `streamlit-ketcher` to enable the drawing editor "
                "(`pip install streamlit-ketcher`). The other two tabs work without it.")
    else:
        with st.container(width=EDITOR_WIDTH):
            seed = st.text_input("Starting SMILES (optional)", "",
                                 placeholder="CC(=O)Oc1ccccc1C(=O)O",
                                 key="draw_seed",
                                 help="Paste a structure to open it in the "
                                      "editor and modify it, instead of "
                                      "drawing it from scratch.")
            seed = seed.strip()
            start = ""
            if seed:
                seed_mol = Chem.MolFromSmiles(seed)
                if seed_mol is None:
                    st.warning("RDKit cannot parse that SMILES, so the editor "
                               "stays empty. Correct it, or just draw.")
                else:
                    start = Chem.MolToSmiles(seed_mol)

            #  The editor loads its molecule when the component mounts and
            #  ignores later changes to that argument, so the seed goes into
            #  the key: a different seed is a different component, which is
            #  what makes the structure actually appear on the canvas.
            editor_key = "ketcher_" + hashlib.md5(start.encode()).hexdigest()[:8]
            drawn = st_ketcher(start, height=EDITOR_HEIGHT, key=editor_key)
            st.caption("Draw the structure, then press **Apply** in the editor "
                       "(bottom right) to send it here.")
            if drawn:
                st.code(drawn, language="text")
                name = st.text_input("Compound name", "drawn structure",
                                     key="draw_name")
                if st.button("Predict", type="primary", key="btn_draw"):
                    set_input([name or "drawn structure"], [drawn])

with tab_text:
    st.caption("One compound per line. Optional name after a comma, semicolon or tab.")
    text = st.text_area("SMILES", height=170, key="text_input",
                        placeholder="CC(=O)Oc1ccccc1C(=O)O, aspirin\n"
                                    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C, caffeine")
    if st.button("Predict", type="primary", key="btn_text"):
        names, smiles = [], []
        for i, line in enumerate(l.strip() for l in text.splitlines()):
            if not line:
                continue
            parts = [p.strip() for p in line.replace("\t", ",").replace(";", ",").split(",")]
            smiles.append(parts[0])
            names.append(parts[1] if len(parts) > 1 and parts[1] else f"cmpd_{i + 1}")
        if smiles:
            set_input(names, smiles)
        else:
            st.warning("Enter at least one SMILES.")

with tab_file:
    upload = st.file_uploader("Excel or CSV with a SMILES column",
                              type=["xlsx", "xls", "csv"])
    if upload is not None:
        if upload.name.lower().endswith(".csv"):
            data = pd.read_csv(upload)
        else:
            book = pd.ExcelFile(upload)
            sheet = st.selectbox("Sheet", book.sheet_names)
            data = book.parse(sheet)
        data.columns = data.columns.astype(str).str.strip()
        columns = list(data.columns)

        smiles_guess = guess_column(columns, ["smiles"])
        name_guess = guess_column(columns, ["name", "symbol", "compound", "id"])
        left, right = st.columns(2)
        smiles_col = left.selectbox(
            "SMILES column", columns,
            index=columns.index(smiles_guess) if smiles_guess else 0)
        name_options = ["(none — number them)"] + columns
        name_col = right.selectbox(
            "Name column", name_options,
            index=name_options.index(name_guess) if name_guess else 0)

        st.caption(f"{len(data)} rows in the file")
        st.dataframe(data.head(10), width="stretch", hide_index=True)

        if st.button("Predict", type="primary", key="btn_file"):
            used = data[data[smiles_col].notna()
                        & (data[smiles_col].astype(str).str.strip() != "")]
            if len(used) < len(data):
                st.info(f"Skipped {len(data) - len(used)} rows without a SMILES.")
            names = (used[name_col].astype(str) if name_col != name_options[0]
                     else pd.Series([f"cmpd_{i + 1}" for i in range(len(used))]))
            set_input(names.to_numpy(), used[smiles_col].astype(str).str.strip().to_numpy())

#  ---------------------------------------------------------------- results
if "input" in st.session_state:
    source = st.session_state["input"].reset_index(drop=True)
    with st.spinner(f"Predicting {len(source)} compound(s)..."):
        result = run(tuple(source["SMILES"]))
    result.insert(0, "Name", source["Name"].to_numpy())
    st.session_state["last_result"] = result
    st.session_state["last_names"] = source["Name"].to_numpy()

    invalid = result.loc[~result["valid_SMILES"], ["Name", "SMILES"]]
    if len(invalid):
        st.error(f"{len(invalid)} SMILES could not be parsed and were left unpredicted.")
        st.dataframe(invalid, width="stretch", hide_index=True)
    if result["counterions_removed"].any():
        st.info(f"{int(result['counterions_removed'].sum())} compound(s) had "
                f"counterions removed — the models were trained on parent structures.")

    st.subheader("Predictions")

    counts = result["AD_flag"].value_counts()
    cols = st.columns(3)
    for col, flag in zip(cols, ["measured", "predicted", "invalid"]):
        col.metric(FLAG_LABEL[flag], int(counts.get(flag, 0)))

    shown_columns = ["Name", "SMILES_std", pred_col, "AD_flag",
                     "Tanimoto_5NN", "Tc_percentile"]
    if SHOW_MAHALANOBIS:
        shown_columns += ["mahalanobis", "mahalanobis_percentile"]
    main = result[shown_columns].copy()
    main["AD_flag"] = main["AD_flag"].map(FLAG_LABEL).fillna(main["AD_flag"])
    main = main.rename(columns={
        "SMILES_std": "SMILES", pred_col: "predicted", "AD_flag": "status",
        "Tanimoto_5NN": "Tc (5NN)", "Tc_percentile": "Tc percentile",
        "mahalanobis": "Mahalanobis",
        "mahalanobis_percentile": "Mahalanobis percentile"})

    spread = result[SPREAD_COLUMN].to_numpy(float)
    main.insert(main.columns.get_loc("predicted") + 1, "predicted ±", [
        "—" if pd.isna(value) else f"{value:.2f} ± {error:.2f}"
        for value, error in zip(main["predicted"], spread)])
    #  A compound already in the training set has a number that came off the
    #  column. Showing it next to the prediction is the whole point of the
    #  "already measured" status: the reader should not have to open the
    #  export to find out what was actually measured.
    if result["measured_in_training"].notna().any():
        main.insert(main.columns.get_loc("predicted"), "measured",
                    result["measured_in_training"].to_numpy())

    if SHOW_PERCENT_HSA:
        main.insert(main.columns.get_loc("predicted ±") + 1, "%HSA bound",
                    pd.Series(percent_hsa(main["predicted"].to_numpy(float))
                              ).round(1).to_numpy())

    show_structures = st.toggle("Show 2D structures", value=len(main) <= 200)
    pngs = structures(tuple(result["SMILES_std"].fillna("")))
    view = main.round(2)
    config = {}
    if show_structures:
        view.insert(1, "structure", [draw.png_data_uri(p) for p in pngs])
        config["structure"] = st.column_config.ImageColumn("structure", width="medium")
        st.dataframe(view, width="stretch", hide_index=True, row_height=90,
                     column_config=config)
    else:
        st.dataframe(view, width="stretch", hide_index=True, column_config=config)

    st.caption(
        f"± is the standard deviation of the {len(bundle['members'])} consensus "
        f"members for that compound: how far the individual models are from "
        f"each other, which is not the same as how far the consensus is from "
        f"the measured value. It is zero when the members agree exactly. For "
        f"reference, the model's error on compounds it had not seen during "
        f"training is {float(meta['reference_rmse']):.2f} {meta['unit']} (RMSE, "
        f"nested cross-validation). The percentile says where the compound "
        f"sits in the training distribution: a low similarity percentile "
        f"means few close analogues were available."
        + (f" **%HSA bound** is the same prediction expressed as percent "
           f"bound to albumin, through the quadratic fit between logKHSA "
           f"and the binding logit measured on this dataset (fit RMSE 0.04 "
           f"{meta['unit']}). It is a change of scale, not a second model, "
           f"and it is capped at 99.5%: above that, percent stops telling "
           f"compounds apart." if SHOW_PERCENT_HSA else ""))

    #  What the similarity column measures. Deliberately descriptive: it
    #  says what the number is, not whether a given compound passes anything.
    st.caption(
        "**Tc (5NN)** is the mean Tanimoto similarity of the compound to its "
        "five nearest training molecules, on the same ECFP4 bits the models "
        "use. It runs from 0.00, nothing structurally in common with "
        "anything in the training set, to 1.00, an identical fingerprint is "
        "already there. Higher means the prediction rests on closer "
        "analogues. The percentile states where the compound falls in the "
        "training set's own distribution of that measure.\n\n"
        + ("**Mahalanobis** is the distance from the centre of the training "
           "set in standardised descriptor space: how far the compound's "
           "overall profile of physicochemical descriptors sits from the "
           "average one, counted in standard deviations and corrected for "
           "the fact that descriptors are correlated with each other. "
           "Higher means a more unusual combination of properties, however "
           "familiar the structure itself may look. The two measure "
           "different things: Tc asks whether the model has seen molecules "
           "built like this one, Mahalanobis whether it has worked in this "
           "region of property space at all.\n\n"
           if SHOW_MAHALANOBIS else
           "The distance of the compound from the centre of the training "
           "set in descriptor space is the second half of the same check "
           "and is in the downloaded file, under `mahalanobis`, with its "
           "own percentile. It asks a different question: not whether the "
           "model has seen molecules built like this one, but whether it "
           "has worked in this region of property space at all.\n\n")
        + "The pair of measures follows Chung et al., J Cheminform 2026, 18:85.")

    with st.expander("Individual members"):
        member_cols = [c for c in result.columns if c.startswith("pred_")]
        st.dataframe(
            result[["Name", pred_col] + member_cols + ["Tanimoto_5NN"]].round(3),
            width="stretch", hide_index=True)
        st.caption("Each member's own prediction for the compound, with the mean "
                   "similarity to its five closest training compounds. How far "
                   "the members sit from each other is what the plus-minus in "
                   "the table above reports.")

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        export = main.copy()
        export.insert(1, "structure", "")
        export.to_excel(writer, sheet_name="predictions", index=False)
        sheet = writer.sheets["predictions"]
        sheet.set_column(1, 1, 30)
        sheet.freeze_panes(1, 2)
        for i, png in enumerate(pngs):
            sheet.set_row(i + 1, 125)
            if png is not None:
                sheet.insert_image(i + 1, 1, f"s{i}.png",
                                   {"image_data": io.BytesIO(png), "x_scale": 0.7,
                                    "y_scale": 0.7, "object_position": 1})
        #  The neighbour column names training compounds, candidate series
        #  included, so it stays out of the file the user walks away with.
        full = result.drop(columns=[c for c in ("nearest_training_compounds",
                                                "nearest_observed")
                                    if c in result.columns])
        full.to_excel(writer, sheet_name="full_output", index=False)
        pd.DataFrame([dict(item=k, value=str(v)) for k, v in meta.items()
                      if k != "metrics"]).to_excel(writer, sheet_name="model", index=False)
    st.download_button("Download results (Excel)", buffer.getvalue(),
                       file_name="logkhsa_predictions.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

#  ---------------------------------------------------------------- chemical space
st.divider()
render_chemical_space(
    bundle, BUNDLE_DIR,
    result=st.session_state.get("last_result"),
    names=st.session_state.get("last_names"))

