import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy.ndimage import rotate, gaussian_filter


def _gaussian_blur(img, ksize):
    """Equivalent to cv2.GaussianBlur(img, (ksize, ksize), 0)."""
    sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    truncate = (ksize - 1) / (2.0 * sigma)
    return gaussian_filter(img, sigma=sigma, truncate=truncate, mode="reflect")


def _plotly_template() -> str:
    """Return 'plotly_dark' or 'plotly_white' matching the active Streamlit theme."""
    try:
        theme_type = st.context.theme.type
    except Exception:
        theme_type = st.get_option("theme.base") or "light"
    return "plotly_dark" if theme_type == "dark" else "plotly_white"


@st.cache_data(show_spinner=False)
def perform_calculation(inner_rad, outer_rad, w_tool, w_lap, offset):
    tool_size = (255, 255)
    tool = np.zeros(tool_size)
    x, y = np.ogrid[:tool_size[0], :tool_size[1]]
    dist_from_center_tool = np.sqrt(
        (x - tool_size[0] // 2) ** 2
        + (y - tool_size[1] // 2 + offset) ** 2
    )

    tool[dist_from_center_tool > outer_rad] = 0
    tool[dist_from_center_tool <= outer_rad] = 1
    tool[dist_from_center_tool <= inner_rad] = 0

    tool = _gaussian_blur(tool, 19)

    tool_speed_x = w_tool * (x - tool_size[0] // 2) + y * 0
    tool_speed_y = w_tool * (y - tool_size[1] // 2 + offset) + x * 0

    lap_speed_x = w_lap * (x - tool_size[0] // 2) + y * 0
    lap_speed_y = w_lap * (y - tool_size[1] // 2) + x * 0

    total_speed = np.sqrt(
        (tool_speed_x - lap_speed_x) ** 2
        + (tool_speed_y - lap_speed_y) ** 2
    )

    lap = np.zeros(tool_size)
    n = 400
    for _ in range(n):
        lap = rotate(lap, 360 / n, reshape=False, order=2)
        lap = lap + tool * total_speed

    lap = _gaussian_blur(lap, 5)

    dist_from_center_lap = np.sqrt(
        (x - tool_size[0] // 2) ** 2 + (y - tool_size[1] // 2) ** 2
    )
    lap[dist_from_center_lap > 127] = np.nan
    lap[dist_from_center_lap < 37] = np.nan

    return lap, tool


def main():
    st.set_page_config(page_title="Abtragssimulation", layout="wide")
    st.title("Abtragssimulation")

    # ---------- Inputs (main frame) ----------
    with st.container(border=True):
        st.subheader("Parameter")
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            inner_d = st.number_input(
                "Abrichter ID [mm]", value=248.0, step=1.0,
                key="inner_d", persist_state="session",
            )
        with c2:
            outer_d = st.number_input(
                "Abrichter AD [mm]", value=286.0, step=1.0,
                key="outer_d", persist_state="session",
            )
        with c3:
            w_tool = st.number_input(
                "Drehzahl Abrichter", value=1.0, step=0.1,
                key="w_tool", persist_state="session",
            )
        with c4:
            w_lap = st.number_input(
                "Drehzahl Schale", value=1.0, step=0.1,
                key="w_lap", persist_state="session",
            )
        with c5:
            offset_mm = st.number_input(
                "Offset Abrichter [mm]", value=225.0, step=1.0,
                key="offset_mm", persist_state="session",
            )

        run = st.button("Calculate", type="primary")

    # ---------- Compute and persist on button press ----------
    if run:
        inner_rad = int(255 / 700 * inner_d / 2)
        outer_rad = int(255 / 700 * outer_d / 2)
        offset    = int(255 / 700 * offset_mm)

        with st.spinner("Simuliere…"):
            lap, tool = perform_calculation(inner_rad, outer_rad, w_tool, w_lap, offset)

        st.session_state["result"] = {
            "lap": lap,
            "tool": tool,
            "inner_d": inner_d,
            "outer_d": outer_d,
            "w_tool": w_tool,
            "w_lap": w_lap,
            "offset_mm": offset_mm,
        }

    # ---------- Render (always, if a result exists) ----------
    result = st.session_state.get("result")
    if result is None:
        st.info("Parameter einstellen und **Calculate** drücken.")
        return

    lap      = result["lap"]
    tool     = result["tool"]
    w_tool_r = result["w_tool"]
    w_lap_r  = result["w_lap"]
    offset_r = result["offset_mm"]

    st.subheader(
        f"Abtragssimulation — Offset: {offset_r} mm, "
        f"Drehzahlverhältnis: {w_tool_r}:{w_lap_r}"
    )

    template = _plotly_template()

    # ---------- Heatmap ----------
    z = -lap - tool * np.nanmax(lap)
    x_vals = np.linspace(-350, 350, 255)
    y_vals = np.linspace(350, -350, 255)

    fig1 = go.Figure(go.Heatmap(
        z=z, x=x_vals, y=y_vals,
        colorscale="Viridis",
        hovertemplate="x=%{x:.1f} mm<br>y=%{y:.1f} mm<br>%{z:.3f}<extra></extra>",
    ))
    fig1.update_layout(
        title="Werkzeug- und Oberflächenform",
        xaxis_title="mm", yaxis_title="mm",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        template=template,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=600,
    )

    # ---------- Profilschnitt ----------
    profile = -lap[5:-5, 127] / np.nanmax(np.abs(-lap))
    x_profile = np.linspace(-350, 350, 245)

    fig2 = go.Figure(go.Scatter(x=x_profile, y=profile, mode="lines"))
    fig2.update_layout(
        title="Profilschnitt",
        xaxis_title="mm", yaxis_title="relativer Abtrag",
        template=template,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=600,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        st.plotly_chart(fig2, use_container_width=True)


if __name__ == "__main__":
    main()
