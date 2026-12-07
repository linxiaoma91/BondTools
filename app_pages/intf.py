import os
import tempfile
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from interferogram import Interferogram


st.set_page_config(page_title="Interferogram Analyzer", layout="wide")
st.title("🔬 Interferogram Analyzer")


def _save_upload(uploaded):
    suffix = os.path.splitext(uploaded.name)[1] or ".dat"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.getbuffer())
    tmp.close()
    return tmp.name


# ------------------------------------------------------------------
# Sidebar: file selection
# ------------------------------------------------------------------
with st.sidebar:
    st.header("📂 File selection")
    mode = st.radio("Source", ["Upload file", "Local path"], horizontal=True)

    filepath = None
    is_temp = False

    if mode == "Upload file":
        up = st.file_uploader("MetroPro .dat / .datx", type=["dat", "datx"])
        if up is not None:
            filepath = _save_upload(up)
            is_temp = True
    else:
        filepath = st.text_input("Absolute path to .dat/.datx", "").strip()

if not filepath or not os.path.isfile(filepath):
    st.info("👈 Please select a .dat/.datx file to analyze.")
    st.stop()

# ------------------------------------------------------------------
# Load interferogram
# ------------------------------------------------------------------
intf = None
try:
    intf = Interferogram(filepath, aperture=1.0)
except Exception as e:
    st.error(f"Could not read file: {e}")
finally:
    if is_temp and os.path.isfile(filepath):
        os.unlink(filepath)          # clean up temp file after loading

if intf is None:
    st.stop()

# ------------------------------------------------------------------
# Flatness parameters
# ------------------------------------------------------------------
st.header("Flatness parameters")

c1, c2, c3 = st.columns(3)
c1.metric("RMS", f"{intf.rms:.2f} nm")
c2.metric("Ra",  f"{intf.ra:.2f} nm")
c3.metric("PV",  f"{intf.pv:.2f} nm")

c4, c5 = st.columns(2)
c4.metric("Power X", f"{intf.power_x:.3f} nm")
c5.metric("Power Y", f"{intf.power_y:.3f} nm")

with st.expander("Metadata / file info"):
    st.json({
        "wavelength_um":          round(float(intf.wavelength), 4),
        "obliquity":              float(intf.obliquity),
        "intf_scale":             float(intf.intf_scale),
        "scale_factor_mm_per_px": float(intf.scale_factor),
        "phase_res":              int(intf.phase_res),
        "phase_grid_wh":          [int(intf.width_phase), int(intf.height_phase)],
        "intensity_grid_wh":      [int(intf.width_int), int(intf.height_int)],
        "center_px_xy":           [int(intf.center_x), int(intf.center_y)],
    })

# ------------------------------------------------------------------
# 2D heatmap plot
# ------------------------------------------------------------------
st.header("Interferogram")

choice = st.radio(
    "Display",
    ["Residual (Piston & Tilt removed)", "Raw phase", "Masked phase"],
    horizontal=True,
)
data = {
    "Residual (Piston & Tilt removed)": intf.global_residual,
    "Raw phase":                        intf.raw_data,
    "Masked phase":                     intf.masked_data,
}[choice]

colorscale = st.selectbox(
    "Colormap",
    ["RdBu_r", "Viridis", "Turbo", "Plasma", "Cividis", "Jet"],
    index=0,
)

# Physical coordinates in mm (scale_factor is mm/px)
x_mm = np.arange(intf.width_phase)  * intf.scale_factor
y_mm = np.arange(intf.height_phase) * intf.scale_factor

heat_kwargs = dict(
    z=data,
    x=x_mm,
    y=y_mm,
    colorscale=colorscale,
    colorbar=dict(title="Height [µm]"),
)
if choice.startswith("Residual"):
    heat_kwargs["zmid"] = 0      # symmetric colorscale around 0

fig = go.Figure(data=go.Heatmap(**heat_kwargs))
fig.update_layout(
    xaxis_title="x [mm]",
    yaxis_title="y [mm]",
    yaxis=dict(scaleanchor="x", scaleratio=1),   # keep aspect ratio
    height=650,
    margin=dict(l=20, r=20, t=20, b=20),
)
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------
# Optional 3D surface
# ------------------------------------------------------------------
if st.checkbox("Show 3D surface"):
    fig3d = go.Figure(data=[go.Surface(
        z=data,
        x=x_mm,
        y=y_mm,
        colorscale=colorscale,
        colorbar=dict(title="Height [µm]"),
    )])
    fig3d.update_layout(
        scene=dict(
            xaxis_title="x [mm]",
            yaxis_title="y [mm]",
            zaxis_title="Height [µm]",
            aspectmode="data",
        ),
        height=700,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig3d, use_container_width=True)
