import streamlit as st

# ----------------------------------------------------------------------
# 1. Page config — must be the first st.* call, once for the whole site
# ----------------------------------------------------------------------
st.set_page_config(page_title="Engineering Tools", layout="wide")


# ----------------------------------------------------------------------
# 2. (Optional) Define a page inline as a function.
#    This avoids creating a separate file just to have a second page,
#    which is what makes the navigation bar appear.
#    Replace this with a real file later, e.g.:
#        about_page = st.Page("app_pages/about.py", title="About", ...)
# ----------------------------------------------------------------------
def about() -> None:
    st.title("About")
    st.markdown(
        "A small collection of engineering calculators.\n"
        "Use the sidebar to switch between tools.\n"
        "\n"
        "[Help save the European river otters!](https://www.duh.de/patenschaften/fischotter/)"
    )


# ----------------------------------------------------------------------
# 3. Define your pages with st.Page
# ----------------------------------------------------------------------
thermal_page = st.Page(
    "app_pages/thermal_stress.py",
    title="Thermal Stress",
    icon=":material/thermostat:",
    default=True,  # landing page
)

polishsim_page = st.Page(
    "app_pages/polish_sim.py",
    title="Polishing Simulator",
    icon=":material/glass_cup:",
)

intf_page = st.Page(
    "app_pages/intf.py",
    title="Interferogram Analyzer",
    icon=":material/glass_cup:",
)

placeholder_page = st.Page(
    "app_pages/placeholder.py",
    title="More Coming Soon!",
    icon=":material/construction:"
)

about_page = st.Page(
    about,
    title="About",
    icon=":material/info:",
)

# Add more apps as you build them, e.g.:
# other_app_page = st.Page(
#     "app_pages/other_app.py",
#     title="Other App",
#     icon=":material/calculate:",
# )


# ----------------------------------------------------------------------
# 4. Group pages into sections (renders as labelled groups in the sidebar)
# ----------------------------------------------------------------------
pages = {
    "Calculators": [
        thermal_page,
        polishsim_page,
        intf_page,
        placeholder_page,
    ],
    "Resources": [
        about_page,
    ],
}


# ----------------------------------------------------------------------
# 5. Build the navigation and run the selected page
# ----------------------------------------------------------------------
pg = st.navigation(pages, position="sidebar", expanded=True)
pg.run()
