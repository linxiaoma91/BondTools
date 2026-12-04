#import json.txt
import json
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ----------------------------------------------------------------------
# 1. Material database (loaded from external JSON file)
# ----------------------------------------------------------------------
# Resolve the path relative to *this script*, not the current working
# directory, so the app keeps working regardless of where it's launched.
DATA_FILE = Path(__file__).parent / "materials.json"
REQUIRED_KEYS = ("E", "nu", "alpha")


def load_materials(path: Path) -> dict:
    """Load and validate the material database.

    Returns {name: {"E": float, "nu": float, "alpha": float}}.
    Raises FileNotFoundError / ValueError with helpful messages.
    """
    if not path.exists():
        raise FileNotFoundError(f"Material database not found: {path}")

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON in {path.name} at line {e.lineno}, "
            f"column {e.colno}: {e.msg}"
        )

    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object at top level.")

    for name, props in data.items():
        if not isinstance(props, dict):
            raise ValueError(f"Material '{name}' must be a JSON object.")
        missing = [k for k in REQUIRED_KEYS if k not in props]
        if missing:
            raise ValueError(
                f"Material '{name}' is missing required key(s): "
                f"{', '.join(missing)}"
            )
        for k in REQUIRED_KEYS:
            if not isinstance(props[k], (int, float)) or isinstance(props[k], bool):
                raise ValueError(
                    f"Material '{name}', key '{k}' must be numeric "
                    f"(got {type(props[k]).__name__})."
                )
    return data


# ----------------------------------------------------------------------
# 2. Streamlit page config (must be the first st.* call)
# ----------------------------------------------------------------------
#st.set_page_config(page_title="Multilayer Thermal Stress", layout="wide")

# ----------------------------------------------------------------------
# 3. Load the material database (with graceful error handling)
# ----------------------------------------------------------------------
try:
    MATERIALS = load_materials(DATA_FILE)
except (FileNotFoundError, ValueError) as e:
    st.error(f"⚠️ Could not load material database: {e}")
    st.stop()

# ----------------------------------------------------------------------
# 4. Default layer stack
# ----------------------------------------------------------------------
DEFAULT_LAYERS = [
    ("Kieselglas",     6.350, True),
    ("α-SiC",          6.350, True),
    ("N-BK7",          0.010, False),
    ("Saphir",         0.005, False),
    ("Chrom",          0.005, False),
]

# ----------------------------------------------------------------------
# 5. Callbacks
# ----------------------------------------------------------------------
def update_from_material(i: int) -> None:
    mat = st.session_state[f"mat_{i}"]
    if mat in MATERIALS:
        st.session_state[f"E_{i}"]     = MATERIALS[mat]["E"]
        st.session_state[f"nu_{i}"]    = MATERIALS[mat]["nu"]
        st.session_state[f"alpha_{i}"] = MATERIALS[mat]["alpha"] * 1e6

def reset_layer(i: int) -> None:
    update_from_material(i)

def on_unit_change(i: int) -> None:
    """Convert the stored thickness value when the user toggles mm <-> nm."""
    new_unit = st.session_state[f"unit_{i}"]
    old_unit = st.session_state[f"prev_unit_{i}"]
    if new_unit == old_unit:
        return
    if old_unit == "mm":
        thick_mm = st.session_state[f"thick_mm_{i}"]
    else:
        thick_mm = st.session_state[f"thick_nm_{i}"] * 1e-6
    if new_unit == "mm":
        st.session_state[f"thick_mm_{i}"] = thick_mm
    else:
        st.session_state[f"thick_nm_{i}"] = thick_mm * 1e6
    st.session_state[f"prev_unit_{i}"] = new_unit

# ----------------------------------------------------------------------
# 6. Session-state initialisation
# ----------------------------------------------------------------------
for i, (mat, thick, active) in enumerate(DEFAULT_LAYERS):
    if mat not in MATERIALS:
        mat = next(iter(MATERIALS))
    defaults = {
        f"mat_{i}":       mat,
        f"E_{i}":         MATERIALS[mat]["E"],
        f"nu_{i}":        MATERIALS[mat]["nu"],
        f"alpha_{i}":     MATERIALS[mat]["alpha"] * 1e6,
        f"thick_mm_{i}":  thick,
        f"thick_nm_{i}":  thick * 1e6,
        f"unit_{i}":      "mm",
        f"prev_unit_{i}": "mm",
        f"active_{i}":    active,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

# ----------------------------------------------------------------------
# 7. Streamlit UI
# ----------------------------------------------------------------------
st.title("Multilayer Thermal Stress Calculator")
st.markdown(
    "First-order Timoshenko multilayer model. "
    "**E, ν and CTE can be edited per layer** — defaults come from the material database. "
    "All calculations use the **biaxial modulus** `E' = E / (1 - ν)`."
)

dT_col, _, _ = st.columns(3)

delta_T = dT_col.number_input(
    "Temperature change ΔT [K]",
    min_value=-1000.0, max_value=1000.0,
    value=120.0, step=10.0,
)
dT_col.caption("Positive ΔT = heating, negative = cooling from deposition temperature.")

st.header("Layer stack")
st.caption(
    "Tick the boxes to include layers. The first active layer is treated as the substrate. "
    "CTE input is in units of 10⁻⁶ / K (ppm/K). ν is dimensionless. "
    "Thickness can be entered in **mm or nm** (toggle per layer)."
)

# ----------------------------------------------------------------------
# 8. Build the active-layer list
# ----------------------------------------------------------------------
layers: list[dict] = []

for i in range(5):
    c0, c1 = st.columns([1, 9])
    with c0:
        active = st.checkbox(f"Layer {i + 1}", key=f"active_{i}")
    with c1:
        if st.session_state[f"unit_{i}"] == "mm":
            thick_disp = f"{st.session_state[f'thick_mm_{i}']:.3f} mm"
        else:
            thick_disp = f"{st.session_state[f'thick_nm_{i}']:.1f} nm"
        title = f"{st.session_state[f'mat_{i}']} — {thick_disp}"

        with st.expander(title, expanded=(i < 2), key=f"expander_{i}", persist_state="session",):
            st.button(
                "↺ Reset E, ν and CTE to material defaults",
                key=f"reset_btn_{i}",
                on_click=reset_layer,
                args=(i,),
            )

            col1, col2, col3, col4, col5, col6 = st.columns([1, 1, 1, 1, 1, 1])
            with col1:
                st.selectbox(
                    "Material",
                    options=list(MATERIALS.keys()),
                    key=f"mat_{i}",
                    on_change=update_from_material,
                    args=(i,),
                    persist_state="session",
                )
            with col2:
                st.number_input(
                    "E [GPa]", key=f"E_{i}",
                    min_value=0.1, max_value=3000.0,
                    step=1.0, format="%.2f",
                    persist_state="session",
                )
            with col3:
                st.number_input(
                    "ν [–]", key=f"nu_{i}",
                    min_value=0.0, max_value=0.5,
                    step=0.01, format="%.3f",
                    persist_state="session",
                )
            with col4:
                st.number_input(
                    "CTE [10⁻⁶ / K]", key=f"alpha_{i}",
                    min_value=-100.0, max_value=200.0,
                    step=0.1, format="%.3f",
                    persist_state="session",
                )
            with col5:
                if st.session_state[f"unit_{i}"] == "mm":
                    st.number_input(
                        "Thickness", key=f"thick_mm_{i}",
                        min_value=1e-6, max_value=100.0,
                        step=0.001, format="%.5f",
                        persist_state="session",
                    )
                else:
                    st.number_input(
                        "Thickness", key=f"thick_nm_{i}",
                        min_value=0.1, max_value=1e8,
                        step=1.0, format="%.1f",
                        persist_state="session",
                    )
            with col6:
                st.radio(
                    "Unit",
                    options=["mm", "nm"],
                    key=f"unit_{i}",
                    horizontal=True,
                    on_change=on_unit_change,
                    args=(i,),
                    persist_state="session",
                )

            E_val  = st.session_state[f"E_{i}"]
            nu_val = st.session_state[f"nu_{i}"]
            E_biax = E_val / (1.0 - nu_val) if nu_val < 1.0 else float("inf")

    if active:
        if st.session_state[f"unit_{i}"] == "mm":
            thick_mm = st.session_state[f"thick_mm_{i}"]
        else:
            thick_mm = st.session_state[f"thick_nm_{i}"] * 1e-6
        layers.append({
            "idx":       i + 1,
            "material":  st.session_state[f"mat_{i}"],
            "E":         st.session_state[f"E_{i}"],
            "nu":        st.session_state[f"nu_{i}"],
            "alpha":     st.session_state[f"alpha_{i}"] * 1e-6,
            "thickness": thick_mm,
        })

# ----------------------------------------------------------------------
# 9. Core calculation
# ----------------------------------------------------------------------
def compute_stress_profile(layers, delta_T):
    n     = len(layers)
    t     = np.array([l["thickness"] for l in layers]) * 1e-3
    E     = np.array([l["E"]         for l in layers]) * 1e9
    nu    = np.array([l["nu"]        for l in layers])
    alpha = np.array([l["alpha"]     for l in layers])

    E_biax = E / (1.0 - nu)

    z_mid = []
    z_acc = 0.0
    for i in range(n):
        z_mid.append(z_acc + t[i] / 2.0)
        z_acc += t[i]
    z_mid = np.array(z_mid)

    EA  = E_biax * t
    Nth = EA * alpha * delta_T
    c   = np.sum(EA * z_mid) / np.sum(EA)
    EI  = EA * ((z_mid - c) ** 2 + t ** 2 / 12.0)
    M   = np.sum(Nth * (z_mid - c))
    kappa = M / np.sum(EI) if np.sum(EI) > 0 else 0.0
    eps0  = -np.sum(EA * (kappa * (z_mid - c) - alpha * delta_T)) / np.sum(EA)

    z_s, sig_s, lab_s = [], [], []
    for i, layer in enumerate(layers):
        z_layer   = np.linspace(z_mid[i] - t[i] / 2, z_mid[i] + t[i] / 2, 51)
        sig_layer = E_biax[i] * (eps0 + kappa * (z_layer - c) - alpha[i] * delta_T) / 1e6
        label     = f"Layer {layer['idx']}: {layer['material']}"
        z_s.extend(z_layer * 1e3)
        sig_s.extend(sig_layer)
        lab_s.extend([label] * len(z_layer))

    df = pd.DataFrame({"z_mm": z_s, "label": lab_s, "sigma_MPa": sig_s})
    return df, c * 1e3, kappa

# ----------------------------------------------------------------------
# 10. Results and plot
# ----------------------------------------------------------------------
if len(layers) == 0:
    st.warning("Please activate at least one layer.")
else:
    df_stress, z_c, kappa = compute_stress_profile(layers, delta_T)

    col1, col2, col3 = st.columns(3)
    col1.metric("Neutral axis from bottom", f"{z_c:.4f} mm")
    col2.metric("Curvature κ",              f"{kappa:.3e} 1/m")
    col3.metric("Radius of curvature",
                f"{(1 / kappa if kappa != 0 else np.inf):.3f} m")

    st.subheader("Stack deformation over substrate length")
    col_len, _, col_sag, col_info = st.columns([1, 1, 1, 1])

    with col_len:
        substrate_length = st.number_input(
            "Substrate length L [mm]",
            min_value=0.1, max_value=10000.0,
            value=25.0, step=1.0, format="%.2f",
        )

    if kappa == 0:
        R_mm = float("inf")
        sagitta_mm = 0.0
        sagitta_nm = 0.0
        warning_msg = None
    else:
        R_mm = (1.0 / abs(kappa)) * 1000.0
        half_L = substrate_length / 2.0
        if half_L >= R_mm:
            sagitta_mm = float("nan")
            sagitta_nm = float("nan")
            warning_msg = (
                f"Substrate length L = {substrate_length:.2f} mm exceeds "
                f"2·|R| = {2*R_mm:.4f} mm — no circular arc can span that chord."
            )
        elif half_L / R_mm < 1e-4:
            sagitta_mm = substrate_length ** 2 / (8.0 * R_mm)
            sagitta_nm = sagitta_mm * 1e6
            warning_msg = None
        else:
            sagitta_mm = R_mm - np.sqrt(R_mm ** 2 - half_L ** 2)
            sagitta_nm = sagitta_mm * 1e6
            warning_msg = None

    with col_sag:
        st.metric(
            "PV deformation (sagitta)",
            f"{sagitta_nm:.2f} nm" if np.isfinite(sagitta_nm) else "—",
        )

    with col_info:
        if warning_msg is not None:
            st.warning(warning_msg)

    st.caption(
        "**PV interpretation:** the sagitta is the peak-to-valley height of "
        "the bent surface over the substrate length — i.e. the maximum "
        "deviation from the chord (flat reference). It is exactly the PV "
        "figure you would measure over that aperture on an interferometer "
        "or optical flat."
    )

    # ------------------------------------------------------------------
    # Stress vs depth plot
    #   thick layers (≥ 0.1 mm): continuous line only
    #   thin  layers (< 0.1 mm): line + mid-depth marker
    # ------------------------------------------------------------------
    SYMBOLS = ["circle", "square", "diamond",
               "triangle-up", "triangle-down",
               "cross", "x", "star"]
    THIN_THRESHOLD_MM = 0.1

    label_to_thickness = {
        f"Layer {l['idx']}: {l['material']}": l["thickness"]
        for l in layers
    }

    fig = go.Figure()
    for k, label in enumerate(df_stress["label"].unique()):
        sub = df_stress[df_stress["label"] == label]

        fig.add_trace(go.Scatter(
            x=sub["z_mm"],
            y=sub["sigma_MPa"],
            mode="lines",
            name=label,
            line=dict(width=2),
            legendgroup=label,
        ))

        if label_to_thickness.get(label, float("inf")) < THIN_THRESHOLD_MM:
            mid = sub.iloc[len(sub) // 2]
            fig.add_trace(go.Scatter(
                x=[mid["z_mm"]],
                y=[mid["sigma_MPa"]],
                mode="markers",
                marker=dict(
                    size=10,
                    symbol=SYMBOLS[k % len(SYMBOLS)],
                    line=dict(width=1, color="white"),
                ),
                name=label,
                legendgroup=label,
                showlegend=False,
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "z = %{x:.6f} mm<br>"
                    "σ = %{y:.2f} MPa<extra></extra>"
                ),
            ))

    z_if = 0.0
    for l in layers:
        fig.add_vline(x=z_if, line_dash="dash", line_color="grey", opacity=0.5)
        z_if += l["thickness"]
    fig.add_vline(x=z_if, line_dash="dash", line_color="grey", opacity=0.5)

    fig.update_layout(
        title="Thermal stress vs. depth ",
        xaxis_title="Depth z [mm]   (0 = bottom of first active layer)",
        yaxis_title="Stress σ [MPa]   (positive = tensile)",
        xaxis=dict(autorange="reversed"),
        height=600,
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------
    # CSV export of the plotted data
    # ------------------------------------------------------------------
    tsv_bytes = (
        df_stress
        .rename(columns={
            "z_mm":      "depth_mm",
            "label":     "layer",
            "sigma_MPa": "stress_MPa",
        })
        [["depth_mm", "stress_MPa", "layer"]]
        .to_csv(index=False, sep="\t", decimal=",", encoding="utf-8")
        .encode("utf-8")
    )

    st.download_button(
        label="⬇️ Download plotted data as CSV",
        data=tsv_bytes,
        file_name="thermal_stress_profile.csv",
        mime="text/tab-separated-values",
        help=(
            "Tab-separated, comma as decimal separator (German/European "
            "locale friendly). Depth is in mm, stress in MPa. "
            "One row per (layer, depth) sample — exactly the plotted data."
        ),
    )

    with st.expander("Per-layer summary", expanded=True):
        summary = []
        for l in layers:
            sub = df_stress[df_stress["label"] == f"Layer {l['idx']}: {l['material']}"]
            summary.append({
                "Layer":          l["idx"],
                "Material":       l["material"],
                "E [GPa]":        l["E"],
                "ν [–]":          l["nu"],
                "E/(1-ν) [GPa]":  l["E"] / (1.0 - l["nu"]),
                "CTE [10⁻⁶/K]":   l["alpha"] * 1e6,
                "Thickness [mm]": l["thickness"],
                "σ_min [MPa]":    sub["sigma_MPa"].min(),
                "σ_max [MPa]":    sub["sigma_MPa"].max(),
            })
        st.dataframe(pd.DataFrame(summary), use_container_width=True)

    st.caption(
        "**Scope & disclaimer.** This tool implements a first-order Timoshenko "
        "biaxial-plate model: linear-elastic, small-deflection, with "
        "temperature-independent material properties, no plasticity, creep, "
        "or interfacial slip. Results are intended for preliminary design and "
        "trend analysis only and are **not** a substitute for validated FEA, "
        "measured curvature/stress data, or a qualified engineering review. "
        "Material data are typical handbook values — verify E, ν and CTE "
        "against your actual process and supplier data before relying on the "
        "output. Provided as-is, without warranty of any kind; use at your own risk."
)
