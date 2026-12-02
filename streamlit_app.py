import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ----------------------------------------------------------------------
# 1. Material database
# ----------------------------------------------------------------------
MATERIALS = {
    "Strontium titanate (SrTiO3)": {
        "E": 285.0,          # GPa
        "nu": 0.24,
        "alpha": 9.2e-6,     # 1/K
    },
    "Fused silica (SiO2)": {
        "E": 72.0,
        "nu": 0.17,
        "alpha": 0.55e-6,
    },
    "TiO2 (rutile)": {
        "E": 230.0,
        "nu": 0.27,
        "alpha": 8.4e-6,
    },
    "Ta2O5": {
        "E": 140.0,
        "nu": 0.23,
        "alpha": 3.0e-6,
    },
    "HfO2": {
        "E": 200.0,
        "nu": 0.29,
        "alpha": 5.9e-6,
    },
    "Al2O3 (sapphire)": {
        "E": 400.0,
        "nu": 0.23,
        "alpha": 5.4e-6,
    },
    "MgF2": {
        "E": 138.0,
        "nu": 0.28,
        "alpha": 12.0e-6,
    },
    "Y2O3": {
        "E": 170.0,
        "nu": 0.30,
        "alpha": 7.0e-6,
    },
}

# ----------------------------------------------------------------------
# 2. Core calculation (first‑order multilayer Timoshenko)
# ----------------------------------------------------------------------
def compute_stress_profile(layers, delta_T):
    """
    layers : list of dicts with keys
             - material (str, must exist in MATERIALS)
             - thickness (float, in **mm**)
             - z_bottom (float, in mm, optional; if missing, stack is built from substrate upward)
    delta_T : float (K)

    Returns
    -------
    df : pandas.DataFrame with columns
         z_mm, material, sigma_MPa, E_GPa, alpha_1_K, thickness_mm
    """
    # Build a consistent list of layers including the substrate (first entry).
    # The substrate is layer 0; subsequent layers are thin films.
    # Thicknesses are converted to metres for the calculation.
    n = len(layers)
    t = np.array([l["thickness"] for l in layers]) * 1e-3          # m
    E = np.array([MATERIALS[l["material"]]["E"] for l in layers]) * 1e9  # Pa
    alpha = np.array([MATERIALS[l["material"]]["alpha"] for l in layers])  # 1/K

    # z‑coordinates of the mid‑plane of each layer, measured from the bottom of the stack.
    # If z_bottom is supplied, use it; otherwise stack layers sequentially.
    if "z_bottom" in layers[0]:
        z_mid = np.array([l["z_bottom"] + l["thickness"] / 2.0 for l in layers]) * 1e-3
    else:
        z_mid = []
        z_accum = 0.0
        for i in range(n):
            z_mid.append(z_accum + t[i] / 2.0)
            z_accum += t[i]
        z_mid = np.array(z_mid)

    # Equivalent axial rigidity and thermal force
    EA = E * t                         # N/m
    Nth = EA * alpha * delta_T         # N/m

    # Neutral axis (centroid of EA)
    c = np.sum(EA * z_mid) / np.sum(EA)

    # Bending stiffness (first‑order Timoshenko)
    EI = EA * ((z_mid - c) ** 2 + t ** 2 / 12.0)

    # Curvature κ = M / EI   with M = Σ Nth*(z_mid – c)
    M = np.sum(Nth * (z_mid - c))
    kappa = M / np.sum(EI)

    # Mid‑plane strain ε₀ so that total axial force = 0
    eps0 = -np.sum(EA * (kappa * (z_mid - c) - alpha * delta_T)) / np.sum(EA)

    # Sample the stress at many z‑points within each layer.
    z_samples = []
    sigma_samples = []
    material_samples = []
    thickness_samples = []

    for i, layer in enumerate(layers):
        # create 51 points through the thickness of layer i
        z_layer = np.linspace(
            z_mid[i] - t[i] / 2.0,
            z_mid[i] + t[i] / 2.0,
            51,
        )
        sigma_layer = E[i] * (
            eps0 + kappa * (z_layer - c) - alpha[i] * delta_T
        ) / 1e6          # convert Pa → MPa
        z_samples.extend(z_layer * 1e3)       # back to mm
        sigma_samples.extend(sigma_layer)
        material_samples.extend([layer["material"]] * len(z_layer))
        thickness_samples.extend([layer["thickness"]] * len(z_layer))

    df = pd.DataFrame({
        "z_mm": z_samples,
        "material": material_samples,
        "sigma_MPa": sigma_samples,
        "thickness_mm": thickness_samples,
    })
    return df, c * 1e3, kappa  # return centroid (mm) and curvature (1/m)

# ----------------------------------------------------------------------
# 3. Streamlit UI
# ----------------------------------------------------------------------
st.set_page_config(page_title="Multilayer Thermal Stress Calculator", layout="wide")
st.title("Multilayer Thermal Stress Calculator")
st.markdown(
    """
    Compute the thermal‑stress distribution in a substrate + thin‑film stack
    using a **first‑order Timoshenko** multilayer approximation.
    """
)

# ----- Sidebar: global parameters -----
with st.sidebar:
    st.header("Global parameters")
    delta_T = st.number_input(
        "Temperature change ΔT [K]",
        min_value=-500.0,
        max_value=500.0,
        value=120.0,
        step=10.0,
    )
    st.caption(
        "Positive ΔT means the stack is heated; negative ΔT means cooling "
        "(e.g., cooling from deposition temperature)."
    )

# ----- Layer editor -----
st.header("Layer stack (substrate first, then thin films)")

# Default stack: SrTiO3 substrate + SiO2 / TiO2 / SiO2
if "layers" not in st.session_state:
    st.session_state.layers = [
        {"material": "Strontium titanate (SrTiO3)", "thickness": 500.0},  # µm? -> use mm?  The Excel uses mm.
        {"material": "Fused silica (SiO2)", "thickness": 0.005},          # mm
        {"material": "TiO2 (rutile)", "thickness": 0.010},               # mm
        {"material": "Fused silica (SiO2)", "thickness": 0.005},          # mm
    ]

# Let the user add / remove layers
col_add, col_remove = st.columns([1, 1])
with col_add:
    if st.button("➕ Add layer"):
        st.session_state.layers.append(
            {"material": "Fused silica (SiO2)", "thickness": 0.005}
        )
with col_remove:
    if st.button("➖ Remove last layer") and len(st.session_state.layers) > 1:
        st.session_state.layers.pop()

# Build a DataFrame for editing
df_layers = pd.DataFrame(st.session_state.layers)

edited_df = st.data_editor(
    df_layers,
    column_config={
        "material": st.column_config.SelectboxColumn(
            "Material",
            options=list(MATERIALS.keys()),
            required=True,
        ),
        "thickness": st.column_config.NumberColumn(
            "Thickness [mm]",
            min_value=1e-6,
            max_value=10.0,
            step=0.001,
            format="%.6f",
        ),
    },
    num_rows="fixed",
    use_container_width=True,
    key="layer_editor",
)

# Convert edited DataFrame back to list of dicts
layers = edited_df.to_dict("records")

# ----------------------------------------------------------------------
# 4. Calculation & plot
# ----------------------------------------------------------------------
if len(layers) < 1:
    st.warning("Please add at least a substrate layer.")
else:
    # Ensure thickness is float
    for l in layers:
        l["thickness"] = float(l["thickness"])

    df_stress, z_centroid, kappa = compute_stress_profile(layers, delta_T)

    # Display key results
    col1, col2, col3 = st.columns(3)
    col1.metric("Neutral axis (from bottom)", f"{z_centroid:.4f} mm")
    col2.metric("Curvature κ", f"{kappa:.3e} 1/m")
    col3.metric("Radius of curvature", f"{1/kappa if kappa != 0 else np.inf:.2f} m")

    # Plotly figure
    fig = go.Figure()

    # One trace per layer (for legend clarity)
    for mat in df_stress["material"].unique():
        sub = df_stress[df_stress["material"] == mat]
        fig.add_trace(
            go.Scatter(
                x=sub["sigma_MPa"],
                y=sub["z_mm"],
                mode="lines",
                name=mat,
                line=dict(width=2),
            )
        )

    # Mark interfaces (horizontal lines)
    # Compute cumulative thicknesses
    z_interfaces = [0.0]
    for l in layers:
        z_interfaces.append(z_interfaces[-1] + l["thickness"])
    for z_if in z_interfaces:
        fig.add_hline(y=z_if, line_dash="dash", line_color="grey", opacity=0.5)

    fig.update_layout(
        title="Thermal stress vs. depth",
        xaxis_title="Stress σ [MPa]   (positive = tensile)",
        yaxis_title="Depth z [mm]   (0 = bottom of substrate)",
        yaxis=dict(autorange="reversed"),   # depth increases downward
        legend_title="Material",
        height=600,
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Show the underlying data (optional)
    with st.expander("Show numerical data"):
        st.dataframe(df_stress, use_container_width=True)

    # Interpretation note
    st.info(
        "**Interpretation:** A positive stress is tensile, negative is compressive. "
        "The plot already accounts for the first‑order bending stiffness of each layer. "
        "The neutral axis and curvature are computed from the full multilayer Timoshenko model."
    )
