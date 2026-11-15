import streamlit as st

st.set_page_config(
    page_title="F1 Strategy Advisor",
    page_icon="🏎️",
    layout="wide",
)

cbr_page = st.Page(
    "pages/cbr_approach.py",
    title="CBR approach",
    icon="🏎️",
    default=True,
)
rl_page = st.Page(
    "pages/reinforcement_learning_approach.py",
    title="Reinforcement learning approach",
    icon="🤖",
)

pg = st.navigation([cbr_page, rl_page])
pg.run()