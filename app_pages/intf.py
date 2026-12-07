import os
import tempfile
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import struct

import struct
import numpy as np


class Interferogram:
    """
    Ein Objekt der Klasse "interferogram" wird mit dem Pfad (filepath : str) zu einer .dat/.datx-Datei instanziiert.
    Es enthält die Methode (__init__) zum Auslesen MetroPro-Parameter und der Phasendaten,
    dem Anfitten von Piston und Tilt, und die Berechnung einiger optischer Kenndaten (rms, ra, pv etc.)
    """

    def __init__(self, filepath, aperture, trim=0):
        # --- Laden der Datei und Auslesen der Parameter (unverändert) ---
        file = open(filepath, "rb")
        data = file.read()
        file.close()

        self.wavelength   = struct.unpack('>f', data[168:172])[0] * 1000 * 1000
        self.obliquity    = struct.unpack('>f', data[176:180])[0]
        self.intf_scale   = struct.unpack('>f', data[164:168])[0]
        self.scale_factor = struct.unpack('>f', data[184:188])[0] * 1000
        self.phase_res    = struct.unpack('>h', data[218:220])[0]

        self.width_phase  = struct.unpack('>h', data[68:70])[0]
        self.height_phase = struct.unpack('>h', data[70:72])[0]
        self.width_int    = struct.unpack('>h', data[52:54])[0]
        self.height_int   = struct.unpack('>h', data[54:56])[0]

        start_byte = self.width_int * self.height_int * 2 + 834
        raw_data = np.frombuffer(data[start_byte:start_byte + 4 * self.width_phase * self.height_phase], dtype='>i4')
        raw_data = np.array(raw_data, dtype='float')
        raw_data[raw_data >= 2147483640] = np.nan
        raw_data = self.obliquity * self.intf_scale * raw_data / 32768 * self.wavelength
        self.raw_data = raw_data.flatten().reshape(self.height_phase, self.width_phase)

        # (unbenutzte Zentren-Bestimmung – beibehalten, schadet nicht)
        self.center_x = int(np.floor(self.raw_data.shape[0] / 2))
        self.center_y = int(np.floor(self.raw_data.shape[1] / 2))

        # Initial: keine Maskierung, dann optional trim + Fit
        self.masked_data = self.raw_data.copy()
        self.trim(trim)          # ruft intern _compute_fit() auf

    # ------------------------------------------------------------------
    # NEU: trim-Methode
    # ------------------------------------------------------------------
    def trim(self, n_pixels):
        """
        Maskiert (setzt auf NaN) die äußersten n_pixels Zeilen und Spalten
        des Interferogramms. Die Rohdaten bleiben unverändert; nur die
        Analysemaske (self.masked_data) wird neu aufgebaut.

        Funktioniert für jede Probenform, weil Fit und Kenngrößen alle
        NaN-Werte ignorieren. Mindestens eine Zeile/Spalte bleibt erhalten.

        Parameters
        ----------
        n_pixels : int
            Anzahl der Randpixel, die auf jeder Seite abgeschnitten werden.
            Werte <= 0 bedeuten: kein Trim.
        """
        n = max(int(n_pixels), 0)
        h, w = self.raw_data.shape

        # mindestens 1 Zeile/Spalte übrig lassen (sonst lstsq-Fehler)
        ny = min(n, max(h - 1, 0))
        nx = min(n, max(w - 1, 0))

        mask = np.zeros((h, w), dtype=bool)
        if ny > 0:
            mask[:ny, :]    = True
            mask[h - ny:, :] = True
        if nx > 0:
            mask[:, :nx]    = True
            mask[:, w - nx:] = True

        self.masked_data = np.where(mask, np.nan, self.raw_data)
        self.trim_n = n                 # für Anzeige / Info
        self._compute_fit()

    # ------------------------------------------------------------------
    # NEU: ausgelagerte Fit- und Parameterberechnung
    # ------------------------------------------------------------------
    def _compute_fit(self):
        # Globale Koordinatengitter (wie bisher)
        x = np.linspace(-self.masked_data.shape[1] / 2 * self.scale_factor,
                         self.masked_data.shape[0] / 2 * self.scale_factor,
                         self.masked_data.shape[1])
        y = np.linspace(-self.masked_data.shape[1] / 2 * self.scale_factor,
                         self.masked_data.shape[0] / 2 * self.scale_factor,
                         self.masked_data.shape[0])
        xx, yy = np.meshgrid(x, y)

        # Fit von Piston, Tilt, Power und Twist über alle Nicht-NaN-Werte
        missing = np.isnan(self.masked_data)
        xf = xx[~missing].flatten()
        yf = yy[~missing].flatten()
        fit = np.array([xf * 0 + 1, xf, yf, xf ** 2, yf ** 2, xf * yf]).T
        zz  = self.masked_data[~missing].flatten()
        coeff, _r, _rank, _s = np.linalg.lstsq(fit, zz, rcond=None)

        # Kenngrößen
        self.global_residual = self.masked_data - coeff[0] - xx * coeff[1] - yy * coeff[2]
        res = self.global_residual[~np.isnan(self.global_residual)]
        self.rms = np.sqrt(np.mean(res ** 2)) * 1000
        self.ra  = np.mean(np.abs(res)) * 1000
        self.pv  = abs(np.max(res) - np.min(res)) * 1000
        self.power_x = coeff[3] * (self.global_residual.shape[1] * self.scale_factor) ** 2 / 4 * 1000
        self.power_y = coeff[4] * (self.global_residual.shape[0] * self.scale_factor) ** 2 / 4 * 1000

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
# --- in the main area, before loading ---
st.subheader("📂 Select interferogram")
trim_px = st.slider(
    "Trim outermost pixels (mask to NaN)",
    min_value=0, max_value=200, value=0, step=1,
    help="Cuts away the outer n pixels of the interferogram mask. "
         "The data is not modified, only excluded from the fit and metrics.",
)
up = st.file_uploader("MetroPro .dat / .datx", type=["dat", "datx"])
if up is None:
    st.info("Please upload a .dat/.datx file to analyze.")
    st.stop()

filepath = _save_upload(up)
try:
    intf = Interferogram(filepath, aperture=1.0, trim=trim_px)   # <- trim here
except Exception as e:
    st.error(f"Could not read file: {e}")
    st.stop()
finally:
    if os.path.isfile(filepath):
        os.unlink(filepath)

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
