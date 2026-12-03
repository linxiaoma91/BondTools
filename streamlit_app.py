import streamlit as st

# 1. Set the page config once for the whole site
st.set_page_config(page_title="Engineering Tools", layout="wide")

# 2. Define your pages with st.Page
#    Use titles and icons to make the navigation clear.
thermal_page = st.Page(
    "app_pages/thermal_stress.py",
    title="Thermal Stress",
    icon=":material/thermostat:",
    default=True,  # This makes it the landing page
)

# Add other apps as you build them
# other_app_page = st.Page("app_pages/other_app.py", title="Other App", icon=":material/calculate:")

# 3. Group pages into sections (optional, but recommended for organization)
#    Passing a dictionary creates labeled sections in the sidebar.
# In streamlit_app.py, before building the pages dict:
about_page = st.Page(
    "app_pages/about.py",
    title="About",
    icon=":material/info:",
)

pages = {
    "Calculators": [thermal_page],
    "Resources": [about_page],   # second page triggers the nav bar
}
    ],
    # You can add more sections later, e.g.:
    # "Resources": [
    #     st.Page("app_pages/about.py", title="About", icon=":material/info:"),
    # ],
}

# 4. Build the navigation and run the selected page
#    position="sidebar" is the default and creates your vertical navbar.
pg = st.navigation(pages, position="sidebar", expanded=True)
pg.run()
