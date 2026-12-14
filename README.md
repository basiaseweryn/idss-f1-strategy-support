# idss-f1-strategy-support
A repository for developing an intelligent decision support system for Formula 1 pit stop strategy. The system utilizes two approaches: case-based reasoning and reinforcement learning. Additionaly the system features an eXplainable AI page, that visualizes the processes behind models' results. The project is visualised in a streamlit dashboard.


To run the Streamlit UI:
1. install project requirements
2. run
```bash
streamlit run app/app.py
```

If you want to do it a virtual environment (using venv):
```bash
python -m venv .venv    
```

```bash
.venv\Scripts\Activate.ps1   
```

```bash
python -m pip install -r requirements.txt 
```

```bash
python -m streamlit run app/app.py  
```

CURRENT CBR DATASET: idss-f1-strategy-support/data/f1_race_states_combined_2021_2026.csv

---

