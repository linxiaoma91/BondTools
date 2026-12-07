import os
import tempfile
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import struct


class Interferogram:
    """
    Ein Objekt der Klasse "interferogram" wird mit dem Pfad (filepath : str) zu einer .dat/.datx-Datei instanziiert.
    Es enthält die Methode (__init__) zum Auslesen MetroPro-Parameter und der Phasendaten,
    dem Anfitten von Piston und Tilt, und die Berechnung einiger optischer Kenndaten (rms, ra, pv etc.)
    """

    def __init__(self, filepath, trim=0):
        # Laden der Datei und auslesen von Parametern und Phasendaten
        file = open(filepath, "rb")
        data = file.read()
        file.close()

        self.wavelength = struct.unpack('>f', data[168:172])[0] * 1000 * 1000  # Standardeinheit [m] -> Ausgabe in µm
        self.obliquity = struct.unpack('>f', data[176:180])[0]  # Obliquity-Factor, default = 1
        self.intf_scale = struct.unpack('>f', data[164:168])[0]  # Wellenlängen pro fr, default = 0.5
        self.scale_factor = struct.unpack('>f', data[184:188])[0] * 1000  # mm/pixel
        self.phase_res = struct.unpack('>h', data[218:220])[
            0]  # Auflösung, nicht implementiert, immer 'High' wird angenommen

        self.width_phase = struct.unpack('>h', data[68:70])[0]
        self.height_phase = struct.unpack('>h', data[70:72])[0]
        self.width_int = struct.unpack('>h', data[52:54])[0]
        self.height_int = struct.unpack('>h', data[54:56])[0]

        start_byte = self.width_int * self.height_int * 2 + 834
        raw_data = np.frombuffer(data[start_byte:start_byte + 4 * self.width_phase * self.height_phase], dtype='>i4')
        raw_data = np.array(raw_data, dtype='float')
        raw_data[raw_data >= 2147483640] = np.nan
        raw_data = self.obliquity * self.intf_scale * raw_data / 32768 * self.wavelength
        # 32768 für PhaseRes = High (default), 4096 für PhaseRes = Normal
        self.raw_data = raw_data.flatten().reshape(self.height_phase, self.width_phase)

        # Bestimmung des Mittelpunkts für runde (und rechteckige?) Proben
        threshold = 0.95
        offset_left, offset_right, offset_top, offset_bottom = 0, 0, 0, 0

        missing_data_cols = np.count_nonzero(np.isnan(self.raw_data), axis=0)
        missing_data_rows = np.count_nonzero(np.isnan(self.raw_data), axis=1)

        # Bestimmung des Kreismittelpunktes
        self.center_x = int(np.floor((offset_left + (self.raw_data.shape[0] - offset_left)) / 2))
        self.center_y = int(np.floor((offset_top + (self.raw_data.shape[1] - offset_bottom)) / 2))

        self.trim = int(trim)
        masked = self.raw_data.copy()
        if self.trim > 0:
            valid = ~np.isnan(masked)
            for _ in range(self.trim):
                valid = self._erode_8(valid)
            masked = np.where(valid, masked, np.nan)
        self.masked_data = masked

        #self.masked_data = self.raw_data  # keine Maskierung

        # Globale Koordinatengitter erstellen, auf denen die Phasendaten interpoliert werden
        x = np.linspace(-self.masked_data.shape[1] / 2 * self.scale_factor,
                        self.masked_data.shape[0] / 2 * self.scale_factor, self.masked_data.shape[1])
        y = np.linspace(-self.masked_data.shape[1] / 2 * self.scale_factor,
                        self.masked_data.shape[0] / 2 * self.scale_factor, self.masked_data.shape[0])
        xx, yy = np.meshgrid(x, y)

        # Fit von Piston, Tilt, Power und Twist über alle Werte, die nicht "nan" sind
        missing = np.isnan(self.masked_data)
        x = xx[~missing].flatten()
        y = yy[~missing].flatten()
        fit = np.array([x * 0 + 1, x, y, x ** 2, y ** 2, x * y]).T
        zz = self.masked_data[~missing].flatten()
        coeff, _r, _rank, _s = np.linalg.lstsq(fit, zz, rcond=None)

        # Berechnung einiger Oberflächenparameter
        self.global_residual = self.masked_data - coeff[0] - xx * coeff[1] - yy * coeff[2]
        self.rms = np.sqrt(np.mean(self.global_residual[~np.isnan(self.global_residual)] ** 2)) * 1000
        self.ra = np.mean(np.abs(self.global_residual[~np.isnan(self.global_residual)])) * 1000
        self.pv = abs(np.max(self.global_residual[~np.isnan(self.global_residual)]) - np.min(
            self.global_residual[~np.isnan(self.global_residual)])) * 1000
        self.power_x = coeff[3] * (self.global_residual.shape[1] * self.scale_factor) ** 2 / 4 * 1000
        self.power_y = coeff[4] * (self.global_residual.shape[0] * self.scale_factor) ** 2 / 4 * 1000

        @staticmethod
        def _erode_8(mask):
            """One step of 8-connected erosion on a boolean validity mask."""
            h, w = mask.shape
            padded = np.pad(mask, 1, constant_values=False)
            out = mask.copy()
            for dy in (0, 1, 2):
                for dx in (0, 1, 2):
                    if dy == 1 and dx == 1:
                        continue
                    out &= padded[dy:dy + h, dx:dx + w]
            return out


# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(page_title="Interferogram Analyzer", layout="wide")
st.title("🔬 Interferogram Analyzer")


def _save_upload(uploaded):
    suffix = os.path.splitext(uploaded.name)[1] or ".dat"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.getbuffer())
    tmp.close()
    return tmp.name


# ------------------------------------------------------------------
# File upload (main area, above the analyzer)
# ------------------------------------------------------------------
st.subheader("📂 Select interferogram")
up = st.file_uploader("MetroPro .dat / .datx", type=["dat", "datx"])

if up is None:
    st.info("Please upload a .dat/.datx file to analyze.")
    st.stop()


trim = st.number_input(
    "Trim (px)",
    min_value=0, max_value=100, value=0, step=1,
    help="Erode the valid region n times (8-connected). Each iteration removes "
         "every pixel adjacent to a NaN value.",
)

filepath = _save_upload(up)
is_temp = True

# ------------------------------------------------------------------
# Load interferogram
# ------------------------------------------------------------------
intf = None
try:
    intf = Interferogram(filepath, trim=int(trim))
except Exception as e:
    st.error(f"Could not read file: {e}")
finally:
    if is_temp and os.path.isfile(filepath):
        os.unlink(filepath)  # clean up temp file after loading

if intf is None:
    st.stop()

# ------------------------------------------------------------------
# Flatness parameters
# ------------------------------------------------------------------
st.header("Flatness parameters")

c1, c2, c3 = st.columns(3)
c1.metric("RMS", f"{intf.rms:.2f} nm")
c2.metric("Ra", f"{intf.ra:.2f} nm")
c3.metric("PV", f"{intf.pv:.2f} nm")

c4, c5 = st.columns(2)
c4.metric("Power X", f"{intf.power_x:.3f} nm")
c5.metric("Power Y", f"{intf.power_y:.3f} nm")

with st.expander("Metadata / file info"):
    st.json({
        "wavelength_um": round(float(intf.wavelength), 4),
        "obliquity": float(intf.obliquity),
        "intf_scale": float(intf.intf_scale),
        "scale_factor_mm_per_px": float(intf.scale_factor),
        "phase_res": int(intf.phase_res),
        "phase_grid_wh": [int(intf.width_phase), int(intf.height_phase)],
        "intensity_grid_wh": [int(intf.width_int), int(intf.height_int)],
        "center_px_xy": [int(intf.center_x), int(intf.center_y)],
    })

# ------------------------------------------------------------------
# 2D heatmap plot
# ------------------------------------------------------------------
st.header("Interferogram")

# Display options in two inline columns
col_choice, col_cmap, col_3d = st.columns([2, 1, 1])
with col_choice:
    choice = st.radio(
        "Display",
        ["Residual (Piston & Tilt removed)", "Raw phase", "Masked phase"],
        horizontal=True,
    )
with col_cmap:
    colorscale = st.selectbox(
        "Colormap",
        ["RdBu_r", "Viridis", "Turbo", "Plasma", "Cividis", "Jet"],
        index=0,
    )
with col_3d:
    show_3d = st.checkbox("Show 3D surface")

data = {
    "Residual (Piston & Tilt removed)": intf.global_residual,
    "Raw phase": intf.raw_data,
    "Masked phase": intf.masked_data,
}[choice]

# Physical coordinates in mm (scale_factor is mm/px)
x_mm = np.arange(intf.width_phase) * intf.scale_factor
y_mm = np.arange(intf.height_phase) * intf.scale_factor

heat_kwargs = dict(
    z=data,
    x=x_mm,
    y=y_mm,
    colorscale=colorscale,
    colorbar=dict(title="Height [µm]"),
)
if choice.startswith("Residual"):
    heat_kwargs["zmid"] = 0  # symmetric colorscale around 0

fig = go.Figure(data=go.Heatmap(**heat_kwargs))
fig.update_layout(
    xaxis_title="x [mm]",
    yaxis_title="y [mm]",
    yaxis=dict(scaleanchor="x", scaleratio=1),  # keep aspect ratio
    height=650,
    margin=dict(l=20, r=20, t=20, b=20),
)
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------
# Optional 3D surface
# ------------------------------------------------------------------
if show_3d:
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
