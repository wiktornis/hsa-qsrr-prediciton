"""The "Chemical space" section of the app: an interactive t-SNE map of the
training set, with the user's compounds marked on it.

The map is fixed — it is computed once when the model bundle is exported, so two
screenshots of it are always comparable. t-SNE has no out-of-sample transform,
so a query compound is placed at the similarity-weighted mean of its nearest
training neighbours: an interpolation that says "this molecule resembles these
neighbours", not a coordinate of its own.
"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from iam_core import draw
from iam_core import space as sp
from iam_core.ad import ordinal
from iam_core.naming import public_mask

QUERY_COLOUR = "#E02B20"      # the user's own compounds
TRAINING_COLOUR = "#8e8e8b"   # one flat grey: the map shows where, not how much

#  Fixed canvas, so the map keeps its shape whatever the browser window does:
#  taller than wide, because the embedding is read vertically as often as not.
#  A thin frame marks where the plotting area ends - without it the cloud just
#  fades into the page and panning feels unbounded.
MAP_WIDTH = 1200
MAP_HEIGHT = 780
FRAME_COLOUR = "#c9c9c4"

#  In-house candidate series are measured compounds like any other and the
#  model learned from them, so they stay on the map and in the neighbour
#  table. What they do not carry is an identity: no name, no structure. The
#  similarity and the measured value are what a reader needs to judge the
#  prediction, and neither of them identifies anything on its own.
from iam_core.naming import ANONYMOUS_LABEL as CANDIDATE_LABEL

NEIGHBOUR_ROW_HEIGHT = 90
NEIGHBOUR_HEADER = 42

MAP_MARGIN = 10               # px, same on all four sides
MAP_PAD = 0.06                # share of the span left as air around the cloud

HOVER_MINE = "My compounds only"
HOVER_ALL = "Every point"


def _centred_ranges(points, width, height, pad=MAP_PAD):
    """Axis ranges that centre `points` in a width x height pixel box and keep
    one unit the same length on both axes.

    Plotly's scaleanchor enforces the 1:1 scale but anchors the cloud wherever
    the autorange happens to leave it, which on a tall canvas strands it in a
    corner. Building both ranges from the data's own centre puts it in the
    middle of the frame and lets it use as much of the box as 1:1 allows.
    """
    x, y = points[:, 0], points[:, 1]
    centre_x, centre_y = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    units_per_pixel = max((x.max() - x.min()) / max(width, 1),
                          (y.max() - y.min()) / max(height, 1), 1e-9)
    units_per_pixel *= 1 + 2 * pad
    half_x, half_y = units_per_pixel * width / 2, units_per_pixel * height / 2
    return ([centre_x - half_x, centre_x + half_x],
            [centre_y - half_y, centre_y + half_y])


def _unique_labels(names):
    """Compound names, disambiguated only where a name repeats, so the pickers
    address one row each."""
    names = [str(n) for n in names]
    counts, seen, out = {}, {}, []
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        out.append(name if counts[name] == 1 else f"{name} [{seen[name]}]")
    return np.array(out, dtype=object)


@st.cache_resource(show_spinner=False)
def _load_map(bundle_dir):
    return sp.load_map(bundle_dir)


@st.cache_data(show_spinner=False)
def _place(smiles_tuple, bundle_dir, k, _bundle, _chart_map):
    fp, ok, _ = sp.query_fingerprints(list(smiles_tuple), _bundle["features"])
    xy, idx, sims, placed = sp.place(fp, _bundle, _chart_map, k=k)
    xy[~ok] = np.nan
    named = public_mask(_bundle["reference"], bundle_dir)
    table_idx, table_sims = sp.neighbours_within(fp, _bundle, named, k=k)
    return xy, idx, sims, placed & ok, table_idx, table_sims


def render(bundle, bundle_dir, result=None, names=None):
    chart_map = _load_map(bundle_dir)
    if chart_map is None:
        st.info("This model bundle carries no chemical-space map. Re-export it "
                "with the map section of the consensus script to enable this view.")
        return

    meta = bundle["meta"]
    unit = meta["unit"]
    reference = bundle["reference"]
    coords = chart_map["coords"]
    extra = chart_map["extra"]
    k = int(chart_map["info"].get("k_neighbours", 5))

    st.subheader("Chemical space")
    n_extra = 0 if extra is None else len(extra["coords"])
    st.caption(
        f"t-SNE of the {len(reference) + n_extra} measured compounds in Tanimoto "
        f"distance on the same ECFP4 bits the models use: {len(reference)} the "
        f"model was trained on and {n_extra} held back for external validation. "
        f"The axes carry no units — only which compounds sit near which other "
        f"compounds means anything. In-house candidate series are on the map "
        f"without their names.")

    has_queries = result is not None and len(result) > 0
    query_names = xy = idx = sims = placed = None
    table_idx = table_sims = None
    shown = None
    hover_scope = HOVER_ALL

    if has_queries:
        query_names = _unique_labels(
            list(names) if names is not None
            else [f"cmpd_{i + 1}" for i in range(len(result))])
        (xy, idx, sims, placed,
         table_idx, table_sims) = _place(tuple(result["SMILES"].astype(str)),
                                         bundle_dir, k, bundle, chart_map)
        shown = np.zeros(len(result), dtype=bool)

    #  ------------------------------------------------- controls
    if has_queries and placed.any():
        options = list(query_names[placed])

        #  A new prediction brings a new option list. Reset the selection to all
        #  of it: carrying names over from the previous set would leave the
        #  widget holding values it no longer offers, which Streamlit rejects.
        if st.session_state.get("space_options") != tuple(options):
            st.session_state["space_options"] = tuple(options)
            st.session_state["space_show"] = options

        #  Both buttons run before the multiselect, so writing the widget's
        #  state here takes effect in the same rerun.
        show_all, clear, scope_column = st.columns([1, 1, 4])
        if show_all.button("Show all", key="space_all"):
            st.session_state["space_show"] = options
        if clear.button("Clear", key="space_clear"):
            st.session_state["space_show"] = []
        hover_scope = scope_column.radio(
            "Hover over", [HOVER_MINE, HOVER_ALL], horizontal=True,
            key="space_hover",
            help="With the whole training set live, the pointer keeps catching "
                 "background compounds. Restrict it to your own and only the "
                 "red points respond.")

        chosen = st.multiselect(
            "Compounds to mark on the map", options, key="space_show",
            help="Names are not printed on the map — hover a red point to see "
                 "which compound it is.")
        shown = placed & np.isin(query_names, chosen)

    #  ------------------------------------------------- figure
    nameable = public_mask(reference, bundle_dir)
    figure = go.Figure()
    training = dict(
        x=coords[:, 0], y=coords[:, 1],
        mode="markers",
        name="training set",
        marker=dict(size=9, opacity=0.65, color=TRAINING_COLOUR,
                    line=dict(width=0.5, color="rgba(255,255,255,0.55)")),
    )
    if hover_scope == HOVER_ALL:
        shown_names = np.where(nameable, reference["Name"].astype(str).to_numpy(),
                               CANDIDATE_LABEL)
        training.update(
            customdata=np.column_stack([shown_names,
                                        reference["observed"].to_numpy(float)]),
            hovertemplate="<b>%{customdata[0]}</b><br>measured %{customdata[1]:.2f} "
                          + unit + "<extra></extra>")
    else:
        training.update(hoverinfo="skip")
    figure.add_trace(go.Scattergl(**training))

    #  The rest of the measured dataset - hold-out test and external groups -
    #  in the same grey as the training set. The map is meant to show the whole
    #  space that was measured, not to tell those parts apart; what the model
    #  learned from is the neighbour table below, not a colour up here.
    if extra is not None:
        rest = dict(
            x=extra["coords"][:, 0], y=extra["coords"][:, 1],
            mode="markers", name="measured, not in training", showlegend=False,
            marker=dict(size=9, opacity=0.65, color=TRAINING_COLOUR,
                        line=dict(width=0.5, color="rgba(255,255,255,0.55)")))
        if hover_scope == HOVER_ALL:
            rest.update(
                customdata=np.column_stack([extra["name"], extra["observed"]]),
                hovertemplate="<b>%{customdata[0]}</b><br>measured "
                              "%{customdata[1]:.2f} " + unit + "<extra></extra>")
        else:
            rest.update(hoverinfo="skip")
        figure.add_trace(go.Scattergl(**rest))

    if has_queries and shown.any():
        pred = result[meta["prediction_column"]].to_numpy(float)
        flags = result["AD_flag"].astype(str).to_numpy()
        text = sp.hover_text(query_names, sims, idx, reference, pred, flags, unit)
        figure.add_trace(go.Scattergl(
            x=xy[shown, 0], y=xy[shown, 1],
            mode="markers",
            name="your compounds",
            marker=dict(size=12, symbol="circle", color=QUERY_COLOUR,
                        line=dict(width=1.6, color="white")),
            hovertext=[t for t, keep in zip(text, shown) if keep],
            hovertemplate="%{hovertext}<extra></extra>",
        ))

    if has_queries:
        unplaced = list(query_names[~placed])
        if unplaced:
            st.warning(
                f"Not placed on the map: {', '.join(unplaced)}. These share no "
                f"fingerprint bits with any training compound, or could not be "
                f"parsed. A position interpolated from neighbours that are not "
                f"neighbours would be misleading, so they are left off.")

    on_map = [coords] + ([extra["coords"]] if extra is not None else [])
    if has_queries and shown.any():
        on_map.append(xy[shown])
    drawn = np.vstack(on_map)
    x_range, y_range = _centred_ranges(drawn,
                                       MAP_WIDTH - 2 * MAP_MARGIN,
                                       MAP_HEIGHT - 2 * MAP_MARGIN)
    frame = dict(showticklabels=False, zeroline=False, showgrid=False,
                 showline=True, linewidth=1, linecolor=FRAME_COLOUR,
                 mirror=True, ticks="")
    figure.update_layout(
        height=MAP_HEIGHT,
        margin=dict(l=MAP_MARGIN, r=MAP_MARGIN, t=MAP_MARGIN, b=MAP_MARGIN),
        xaxis=dict(frame, range=x_range),
        yaxis=dict(frame, range=y_range, scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        hoverlabel=dict(align="left", font_size=12),
        dragmode="pan",
    )
    #  The fixed-width canvas would otherwise sit against the left edge of a
    #  wide window; the outer container centres it on the page.
    with st.container(horizontal_alignment="center"):
        with st.container(width=MAP_WIDTH):
            st.plotly_chart(figure, width="stretch",
                            config=dict(scrollZoom=True, displaylogo=False))

    if not has_queries:
        st.caption("Predict a compound and it will appear on this map as a red "
                   "point, positioned among the training molecules it resembles.")
        return
    if not placed.any():
        return

    #  ------------------------------------------------- neighbour detail
    st.markdown("**Nearest training compounds**")
    choices = list(query_names[placed])
    selected = st.selectbox("Compound", choices, key="space_pick")
    i = int(np.where(query_names == selected)[0][0])
    row = result.iloc[i]

    #  structure, prediction, neighbours — in that reading order, so the number
    #  sits beside the molecule instead of below a tall image.
    structure_col, value_col, table_col = st.columns([1.2, 0.9, 3])
    with structure_col:
        #  Rendered at three times the display size: a 300 px drawing stretched
        #  to fill the column is what made this look pixelated.
        png = draw.mol_png(row["SMILES_std"], 320, 260, scale=3)
        if png is not None:
            st.image(png, caption=selected, width="stretch")

    with value_col:
        value = row[meta["prediction_column"]]
        st.metric(f"predicted ({unit})",
                  f"{value:.2f}" if np.isfinite(value) else "—")
        tc_pct = row.get("Tc_percentile")
        maha_pct = row.get("mahalanobis_percentile")
        if tc_pct == tc_pct and maha_pct == maha_pct:        # not NaN
            st.caption(f"similarity at the {ordinal(tc_pct)} percentile of the "
                       f"training set, descriptor distance at the "
                       f"{ordinal(maha_pct)}")

    with table_col:
        table = sp.neighbour_frame([selected], table_idx[i:i + 1],
                                   table_sims[i:i + 1], reference, unit)
        table.insert(1, "structure",
                     [draw.png_data_uri(draw.mol_png(s, scale=2))
                      for s in table["SMILES"]])
        st.dataframe(
            table.drop(columns=["query", "SMILES", "ref_row"]).round(3),
            hide_index=True, width="stretch",
            row_height=NEIGHBOUR_ROW_HEIGHT,
            height=NEIGHBOUR_HEADER + NEIGHBOUR_ROW_HEIGHT * len(table),
            column_config={
                "structure": st.column_config.ImageColumn("structure",
                                                          width="medium"),
                "similarity (Tanimoto)": st.column_config.ProgressColumn(
                    "similarity", min_value=0.0, max_value=1.0, format="%.3f"),
            })
    n_extra = 0 if extra is None else len(extra["coords"])
    st.caption(
        f"One t-SNE over all {len(reference) + n_extra} measured compounds, in "
        f"Tanimoto distance on the same ECFP4 bits the models use. Your own "
        f"compound is placed differently: t-SNE has no out-of-sample transform, "
        f"so it is interpolated to the similarity-weighted mean of its nearest "
        f"training neighbours. The axes carry no units: only which compounds "
        f"sit near which other compounds means anything.")
