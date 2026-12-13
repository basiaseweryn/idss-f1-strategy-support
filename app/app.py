import streamlit as st
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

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
# rl_page = st.Page(
#     "pages/reinforcement_learning_approach.py",
#     title="Reinforcement learning approach",
#     icon="🤖",
# )

dqn_page = st.Page(
    "pages/dqn_approach.py",
    title="DQN approach",
    icon="🧠",
)
overview_page = st.Page(
    "pages/explainability_overview.py",
    title="Overview & Explainability",
    icon="🔍",
)

pg = st.navigation([cbr_page, dqn_page, overview_page])
pg.run()