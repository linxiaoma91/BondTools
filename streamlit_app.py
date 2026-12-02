import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ----------------------------------------------------------------------
# 1. Material database (E in GPa, CTE in 1/K)
# ----------------------------------------------------------------------
MATERIALS = {
    "Strontium titanate (SrTiO3)": {"E": 285.0, "nu": 0.24, "alpha": 9.2e-6},
    "Fused silica (SiO2)":         {"E": 72.0,  "nu": 0.17, "alpha": 0.55e-6},
    "TiO2 (rutile)":               {"E": 230.0, "nu": 0.27, "alpha": 8.4e-6},
    "Ta2O5":                       {"E": 140.0, "nu": 0.23, "alpha": 3.0e-6},
    "HfO2":                        {"E": 200.0, "nu": 0.29, "alpha": 5.9e-6},
    "Al2O3 (sapphire)":            {"E": 400.0, "nu": 0.23, "alpha": 5.4e-6},
    "MgF2":                        {"E": 138.0, "nu": 0.28, "alpha": 12.0e-6},
    "Y2O3":                        {"E": 170.0, "nu": 0.30, "alpha": 7.0e-6},
}

# Default values for the 5 fixed layers: (name, material, thickness_mm, active)
DEFAULT_LAYERS = [
    ("Substrate", "Strontium titanate (SrTiO3)", 5.000, True),
    ("Layer 1",   "Fused silica (SiO2)",         0.005, True),
    ("Layer 2",   "TiO2 (rutile)",               0.010, True),
    ("Layer 3",   "Fused silica (SiO2)",         0.005, True),
    ("Layer 4",   "Ta2O5",                       0.005, False),
]

# ----------------------------------------------------------------------
# 2. Callbacks (run before the script reruns → safe to write session_state)
# ----------------------------------------------------------------------
def update_from_material(i: int) -> None:
    """Reset E and CTE to the material-database values when material changes."""
    mat = st.session_state[f"mat_{i}"]
    if mat in MATERIALS:
        st.session_state[f"E_{i}"]     = MATERIALS[mat]["E"]
        st.session_state[f"alpha_{i}"] = MATERIALS[mat]["alpha"] * 1e6  # → ppm/K

def reset_layer(i: int) -> None:
    update_from_material(i)

# ----------------------------------------------------------------------
# 3. Session-state initialisation for the 5 fixed layers
# ----------------------------------------------------------------------
if "initialized" not in st.session_state:
    for i, (name, mat, thick, active) in enumerate(DEFAULT_LAYERS):
        st.session_state[f"name_{i}"]   = name
        st.session_state[f"mat_{i}"]    = mat
        st.session_state[f"E_{i}"]      = MATERIALS[mat]["E"]
        st.session_state[f"alpha_{i}"]  = MATERIALS[mat]["alpha"] * 1e6
        st.session_state[f"thick_{i}"]  = thick
        st.session_state[f"active_{i}"] = active
    st.session_state["initialized"] = True

# ----------------------------------------------------------------------
# 4. Streamlit UI
# ----------------------------------------------------------------------
st.set_page_config(page_title="Multilayer Thermal Stress", layout="wide")
st.title("Multilayer Thermal Stress Calculator")
st.markdown(
    "First-order Timoshenko multilayer model. "
    "**Name, E and CTE can be edited per layer** — E/CTE defaults come from the material database."
)

with st.sidebar:
    st.header("Global parameters")
    delta_T = st.number_input(
        "Temperature change ΔT [K]",
        min_value=-1000.0, max_value=1000.0,
        value=120.0, step=10.0,
    )
    st.caption("Positive ΔT = heating, negative = cooling from deposition temperature.")

st.header("Layer stack (5 fixed layers)")
st.caption(
    "Tick the boxes to include layers. The first active layer is treated as the substrate. "
    "CTE input is in units of 10⁻⁶ / K (ppm/K)."
)

# ----------------------------------------------------------------------
# 5. Build the active-layer list from the 5 fixed rows
# ----------------------------------------------------------------------
layers: list[dict] = []

for i in range(5):
    c0, c1 = st.columns([1, 9])
    with c0:
        active = st.checkbox(f"Layer {i + 1}", key=f"active_{i}")
    with c1:
        # Build a human-readable expander title from the current state
        title = (
            f"**{st.session_state[f'name_{i}']}** — "
            f"{st.session_state[f'mat_{i}']} — "
            f"{st.session_state[f'thick_{i}'] * 1000:.2f} µm"
        )
        with st.expander(title, expanded=(i < 4)):
            # Reset button
            st.button(
                "↺ Reset E and CTE to material defaults",
                key=f"reset_btn_{i}",
                on_click=reset_layer,
                args=(i,),
            )

            col_name, col_mat, col_E, col_cte, col_t = st.columns([2, 2.2, 1.2, 1.2, 1.3])
            with col_name:
                st.text_input(
                    "Layer name",
                    key=f"name_{i}",
                    help="Shown in the plot legend and summary table.",
                )
            with col_mat:
                st.selectbox(
                    "Material",
                    options=list(MATERIALS.keys()),
                    key=f"mat_{i}",
                    on_change=update_from_material,
                    args=(i,),
                )
            with col_E:
                st.number_input(
                    "E [GPa]",
                    key=f"E_{i}",
                    min_value=0.1, max_value=3000.0,
                    step=1.0, format="%.2f",
                )
            with col_cte:
                st.number_input(
                    "CTE [10⁻⁶ / K]",
                    key=f"alpha_{i}",
                    min_value=-100.0, max_value=200.0,
                    step=0.1, format="%.3f",
                )
            with col_t:
                st.number_input(
                    "Thickness [mm]",
                    key=f"thick_{i}",
                    min_value=1e-6, max_value=100.0,
                    step=0.001, format="%.5f",
                )

    if active:
        layers.append({
            "idx":       i + 1,
            "name":      st.session_state[f"name_{i}"] or f"Layer {i + 1}",
            "material":  st.session_state[f"mat_{i}"],
            "E":         st.session_state[f"E_{i}"],              # GPa
            "alpha":     st.session_state[f"alpha_{i}"] * 1e-6,   # 1/K
            "thickness": st.session_state[f"thick_{i}"],          # mm
        })

# ----------------------------------------------------------------------
# 6. Core calculation (first-order multilayer Timoshenko)
# ----------------------------------------------------------------------
def compute_stress_profile(layers, delta_T):
    n     = len(layers)
    t     = np.array([l["thickness"] for l in layers]) * 1e-3      # mm → m
    E     = np.array([l["E"]         for l in layers]) * 1e9       # GPa → Pa
    alpha = np.array([l["alpha"]     for l in layers])             # 1/K

    # Mid-plane z-coordinates measured from the bottom of the stack
    z_mid = []
    z_acc = 0.0
    for i in range(n):
        z_mid.append(z_acc + t[i] / 2.0)
        z_acc += t[i]
    z_mid = np.array(z_mid)

    EA  = E * t                      # axial rigidity
    Nth = EA * alpha * delta_T       # equivalent axial thermal force
    c   = np.sum(EA * z_mid) / np.sum(EA)                # neutral axis
    EI  = EA * ((z_mid - c) ** 2 + t ** 2 / 12.0)        # bending stiffness
    M   = np.sum(Nth * (z_mid - c))
    kappa = M / np.sum(EI) if np.sum(EI) > 0 else 0.0    # curvature 1/m
    eps0  = -np.sum(EA * (kappa * (z_mid - c) - alpha * delta_T)) / np.sum(EA)

    z_s, sig_s, lab_s = [], [], []
    for i, layer in enumerate(layers):
        z_layer   = np.linspace(z_mid[i] - t[i] / 2, z_mid[i] + t[i] / 2, 51)
        sig_layer = E[i] * (eps0 + kappa * (z_layer - c) - alpha[i] * delta_T) / 1e6
        label     = layer["name"]
        z_s.extend(z_layer * 1e3)
        sig_s.extend(sig_layer)
        lab_s.extend([label] * len(z_layer))

    df = pd.DataFrame({"z_mm": z_s, "label": lab_s, "sigma_MPa": sig_s})
    return df, c * 1e3, kappa

# ----------------------------------------------------------------------
# 7. Results and plot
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

    fig = go.Figure()
    for label in df_stress["label"].unique():
        sub = df_stress[df_stress["label"] == label]
        fig.add_trace(go.Scatter(
            x=sub["sigma_MPa"], y=sub["z_mm"],
            mode="lines", name=label, line=dict(width=2),
        ))

    # Layer interfaces
    z_if = 0.0
    for l in layers:
        fig.add_hline(y=z_if, line_dash="dash", line_color="grey", opacity=0.5)
        z_if += l["thickness"]
    fig.add_hline(y=z_if, line_dash="dash", line_color="grey", opacity=0.5)

    fig.update_layout(
        title="Thermal stress vs. depth",
        xaxis_title="Stress σ [MPa]   (positive = tensile)",
        yaxis_title="Depth z [mm]   (0 = bottom of first active layer)",
        yaxis=dict(autorange="reversed"),
        legend_title="Layer",
        height=600,
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Per-layer summary"):
        summary = []
        for l in layers:
            sub = df_stress[df_stress["label"] == l["name"]]
            summary.append({
                "Layer":          l["name"],
                "Material":       l["material"],
                "E [GPa]":        l["E"],
                "CTE [10⁻⁶/K]":   l["alpha"] * 1e6,
                "Thickness [mm]": l["thickness"],
                "σ_min [MPa]":    sub["sigma_MPa"].min(),
                "σ_max [MPa]":    sub["sigma_MPa"].max(),
            })
        st.dataframe(pd.DataFrame(summary), use_container_width=True)
