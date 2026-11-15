import streamlit as st

st.title("Case-Based Reasoning Strategy Advisor")
st.caption("Retrieve and compare historical F1 race strategies similar to your current live situation.")

#input form
with st.container(border=True):
    st.subheader("1. Input Live Race State")

    col1, col2, col3 = st.columns(3)

    with col1:
        selected_gp = st.selectbox(
            "Circuit",
            ['Abu Dhabi Grand Prix',
        'Austrian Grand Prix',
        'Azerbaijan Grand Prix',
        'Bahrain Grand Prix',
        'Belgian Grand Prix',
        'British Grand Prix',
        'Dutch Grand Prix',
        'Emilia Romagna Grand Prix',
        'French Grand Prix',
        'Hungarian Grand Prix',
        'Italian Grand Prix',
        'Mexico City Grand Prix',
        'Monaco Grand Prix',
        'Portuguese Grand Prix',
        'Qatar Grand Prix',
        'Russian Grand Prix',
        'Saudi Arabian Grand Prix',
        'Spanish Grand Prix',
        'Styrian Grand Prix',
        'São Paulo Grand Prix',
        'Turkish Grand Prix',
        'United States Grand Prix',
        'Australian Grand Prix',
        'Canadian Grand Prix',
        'Japanese Grand Prix',
        'Miami Grand Prix',
        'Singapore Grand Prix',
        'Las Vegas Grand Prix',
        'Chinese Grand Prix',
        'Malaysian Grand Prix',
        'Spanish Grand Prix (Madrid)'],
        )
        current_lap = st.slider("Current lap", 1, 80, 20)
        compound = st.selectbox("Current tire", ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"])
        tyre_life = st.number_input("Tire age (laps)", 0, 60, 12)

    with col2:
        position = st.number_input("Position", 1, 22, 3)
        gap_ahead = st.number_input("Gap ahead (sec)", 0.0, 60.0, 1.4, 0.1)
        gap_behind = st.number_input("Gap behind (sec)", 0.0, 60.0, 1.8, 0.1)

    with col3:
        incident = st.selectbox("Track status", ["Green", "Yellow flag", "VSC", "Safety car", "Red flag"])
        rainfall = st.radio("Weather", ["Dry", "Rain"], horizontal=True)
        track_temp = st.slider("Track temp (°C)", 10.0, 60.0, 34.0, 0.5)

    k_cases = st.slider("Number of similar cases to retrieve (k)", 1, 10, 3)



#results
st.subheader(f"Top {k_cases} Similar Historical Strategies")
