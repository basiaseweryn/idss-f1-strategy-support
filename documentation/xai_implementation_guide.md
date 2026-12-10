# Wissenschaftliche Dokumentation & Umsetzungs-Leitfaden: Explainable AI (XAI) für das F1-Strategie-IDSS

Dieses Dokument erklärt **vollständig, mathematisch nachvollziehbar und code-nah**, wie das Explainable-AI-System nach unserem abgestimmten Bauplan (`documentation/xai_methods_evaluation_and_plan.md`, Abschnitte 7–10) umgesetzt wurde. Es dient sowohl zum eigenen Nachvollziehen und späteren Anpassen/Rückgängigmachen als auch als wissenschaftliche Grundlage für Bericht und Verteidigung.

---

## 1. Architekturprinzipien & Rückgängig-Garantie (Nicht-Invasivität)

Das System wurde streng nach zwei Leitprinzipien umgesetzt:
1. **Null Änderungen an bestehendem Fremd- oder Modellcode:** Kein einziges Skript in `dqn_sim/`, `RF+RL/`, `utils/cbr.py`, `utils/cbr_settings.py`, `rl/` oder in den bestehenden Einzelseiten (`cbr_approach.py`, `dqn_approach.py`, `rf_dqn_approach.py`, `reinforcement_learning_approach.py`) wurde verändert. Alle Modelle werden **rein lesend (read-only)** ausgewertet.
2. **Readable Minimal Code & triviale Rücksetzbarkeit:** Die gesamte XAI-Logik liegt gebündelt in exakt drei Dateien:
   - `utils/xai.py` — lineare, flach strukturierte XAI-Berechnungslogik ohne überflüssige Klassen-Hierarchien.
   - `utils/xai_calibration_cache.json` — einmalig berechneter, menschenlesbarer JSON-Kalibrierungs-Cache (ECDF-Quantile + Out-of-Sample-Surrogate-Bäume).
   - `app/pages/explainability_overview.py` — schlanke Streamlit-Oberfläche mit Live-Cockpit (oben), 5-System-Konsensleiste (Zone 1) und 4 nach Bedarf berechneten Analyse-Ansichten (Zone 2).

> **Wiederherstellen / Neu-Kalibrieren:**
> - **Nur neu kalibrieren:** `utils/xai_calibration_cache.json` löschen — beim nächsten App-Start berechnet `load_or_build_calibration()` die Tabellen automatisch neu (~29 s einmalig, danach `< 50 ms`).
> - **Komplett rückgängig machen:** `git checkout -- utils/xai.py app/pages/explainability_overview.py` und `utils/xai_calibration_cache.json` entfernen.

---

## 2. Gesamtarchitektur & Datenfluss

```mermaid
flowchart TD
    UI["Live Race Cockpit (app/pages/explainability_overview.py)<br/>Track, Lap (+1/+5), Tire Age, Position, Gaps, Compound, Status, Weather, Temp, Stops, Used"]
    CAL["Cached Calibration (utils/xai_calibration_cache.json)<br/>ECDF-Quantile (600 Val-States) | Out-of-Sample Depth-3 Surrogate-Trees"]

    UI --> B["Benjamin DQN (NN + 4 Seeds | RF + 2 Seeds)<br/>pace_nn / pace_rf + Effective-Gap-Check"]
    UI --> V["Victor RF+RL (DQN + sim_rf.pkl 100 Trees)<br/>OOD-Guard (Dry-only) + Lap-6 Bonus Audit"]
    UI --> C["CBR Whitebox (utils/cbr.py read-only)<br/>Additive c_i / d_i + [Lap, Lap+2] Consensus"]
    UI --> R["Our RL (Maskable PPO + Dueling DDQN + Human BC)<br/>3 Seeds (42/101/202) + 10-Lap Seconds Balance"]

    CAL --> Z1["Zone 1: 5-System Verdict & Calibrated Certainty Cards (~223 ms live)"]
    B --> Z1
    V --> Z1
    C --> Z1
    R --> Z1

    Z1 --> V1["View 1: Local Why & World-Model Check"]
    Z1 --> V2["View 2: Kinematic Pit-Window & 2D Regime Maps (~69 ms)"]
    Z1 --> V3["View 3: CRN-Paired Trajectory Rollout (~949 ms, on-demand)"]
    Z1 --> V4["View 4: Global Out-of-Sample Surrogate Rules & Audit (<5 ms)"]
```

---

## 3. Wissenschaftliche Methodik im Detail

### 3.1 Kalibrierter 2-Stufen-Confidence-Score (Ersatz für naives `(Q1 - Q2)/(Q1 - Q4)`)

Die frühere Formel $\frac{Q_{(1)} - Q_{(2)}}{Q_{(1)} - Q_{(4)}}$ versagte mathematisch bei Gleichstand zweier Boxen-Mischungen (*Compound-Tie-Paradoxon*), bei flachem Rauschen (*Flat-Noise-Inflation*) und auf unmodellierten Zuständen (*OOD-Überkonfidenz*).

In `utils/xai.py` (`explain_dqn_decision`) berechnen wir stattdessen einen **skalenfreien, zweistufigen und epistemisch abgesicherten Confidence Score**:

1. **Regen-Kollaps (Benjamin `env_v2.py`):** Sobald im Referenzrennen `env.R["rain"][t] >= 0.5` gilt, montieren die Aktionen `1, 2, 3` physikalisch identisch `INTERMEDIATE`. `_collapse_actions()` fasst diese drei Köpfe zu einer einzigen effektiven Aktion **`Pit Intermediate`** mit $Q_{\text{eff}} = \max_{a \in \{1,2,3\} \cap \mathcal{A}_{\text{valid}}} Q(s, a)$ zusammen.
2. **Stufe 1 — Pit-vs.-Stay ECDF-Perzentil ($C_{\text{act}}$):**
   $$\Delta Q_{\text{pit}}(s) = \max_{a \in \mathcal{A}_{\text{valid}}(s) \setminus \{0\}} Q(s, a) - Q(s, 0)$$
   $$C_{\text{act}}^{(m)}(s) = 100 \cdot \hat{F}_{|\Delta Q_{\text{pit}}^{(m)}|}\!\left(\left|\Delta Q_{\text{pit}}^{(m)}(s)\right|\right) \in [0, 100\,\%]$$
   Dabei ist $\hat{F}$ die empirische Verteilungsfunktion (101 Quantil-Stützstellen) auf $M = 600$ realen Validierungszuständen aus `rl/data/master_race_splits_70_15_15.csv` (`Split == "validation"`).
3. **Stufe 2 — Mischungs-ECDF ($C_{\text{comp}}$):**
   Bei mindestens zwei zulässigen Boxen-Mischungen misst $C_{\text{comp}}^{(m)}(s) = 100 \cdot \hat{F}_{\Delta Q_{\text{comp}}^{(m)}}(Q_{\text{pit},(1)} - Q_{\text{pit},(2)})$ getrennt die Sicherheit der Reifenwahl. Bei nur einer legalen Mischung (z. B. Regen oder letzte Pflicht-Mischung) wird `N/A (1 legal)` ausgegeben.
4. **Epistemische Stabilität ($E_{\text{epistemic}} \in [0, 1]$):**
   - **Benjamin NN / RF:** Anteil der unabhängig trainierten Multi-Seed-Checkpoints aus `dqn_sim/experiments/runs/` (**4 Seeds** `s0..s3` für NN, **2 Seeds** `s0..s1` für RF), die derselben Grundentscheidung (`Pit` vs. `Stay`) zustimmen.
   - **Victor RF+RL:** Streuung $\sigma_{\text{RF}}$ über alle **100 Einzelbäume** seines Random-Forest-Weltmodells `sim_rf["pos"].estimators_` für die empfohlene Aktion, umgerechnet in die inverse Validierungs-ECDF: $S_{\text{world}} = 1 - \hat{F}_{\sigma_{\text{RF}}}(\sigma_{\text{RF}})$.
5. **Domain-Validity-Gate ($g_{\text{OOD}} \in \{0, 0.5, 1\}$) & Rule Override:**
   - $g_{\text{OOD}} = 0.0$: Victor bei `Weather == Rain` oder `Compound ∈ {INTERMEDIATE, WET}` (`Out-of-Domain`).
   - $g_{\text{OOD}} = 0.5$: Benjamin, wenn `reset_live()` die eingegebenen Gaps um $> 1{,}0\,\text{s}$ heimlich beschneidet (`effective_gap_ahead`/`effective_gap_behind`) oder wenn der Nutzer `Rain` auf einem trockenen Referenzrennen einstellt (`env.R["rain"][t] == 0`).
   - **Harter Regelzwang (`Rule Override`):** Wenn `env.action_valid` den Boxenstopp sperrt oder FIA Regel D in der vorletzten Runde einen Pflichtstopp erzwingt, wird `100.0 %` mit Badge **`Rule Override`** angezeigt.
   - **Gesamtformel (ohne Override):**
     $$C_{\text{total}}(s) = g_{\text{OOD}}(s) \cdot \left(0.65 \cdot C_{\text{act}}(s) + 0.35 \cdot 100 \cdot E_{\text{epistemic}}(s)\right)$$

---

### 3.2 Direkter Blick ins Weltmodell („World-Model Reality Check“)

Statt das RL-Netz isoliert zu betrachten, fragt `utils/xai.py` direkt das jeweilige physikalische/gelernte Weltmodell ab:
- **Benjamin (`pace_nn` / `pace_rf` + `env_v2.py`):** Berechnet aus `sd.pace_features(...)` den vorhergesagten Pace-Gewinn frischer `SOFT / MEDIUM / HARD`-Reifen in `s/lap`, den aktuellen Boxenverlust `_pit_loss(inc)` in Sekunden sowie Rejoin-Position, verlorene Plätze und Verkehrsdichte aus `_rejoin(inc)`.
- **Victor (`sim_rf.pkl`):** Vergleicht für den aktuellen Zustand direkt `sim_rf["pos"]` (`PittedThisLap = 0` vs. `1`) inklusive Baum-Streuung `± std` und prüft explizit die Reward-Hack-Bedingung (`lap > 5` und `< 2` genutzte Mischungen → **`+20.0`-Bonus in `RF+RL/f1_env_en.py` Zeile 160**).
- **Unser `rl/`-Ansatz (`rl/simulator.py`):** Zerlegt die Entscheidung für die nächsten 10 Runden in eine physikalische **Sekundenbilanz** (`Tire Gain + SC Saving − Pit Loss − Rejoin Traffic = Net 10-Lap Balance`) und trianguliert **3 Paradigmen** gleichzeitig: `Maskable PPO` ($\pi_\theta(a|s)$, Critic $V_\phi(s)$, 3 Seeds `42/101/202`), `Masked Dueling DDQN` (native Zerlegung $Q(s,a) = V(s) + \tilde{A}(s,a)$ aus `trunk -> value_head / adv_head`) und `Historical BC` (menschlicher F1-Durchschnitt).

---

### 3.3 Exakte CBR-Whitebox-Zerlegung (`explain_cbr_decision`)

Die Funktion ruft `utils/cbr.py::retrieve_similar_cases` unverändert auf und rekonstruiert anschließend exakt die interne Ähnlichkeitsformel ohne jeden Approximationsfehler:
$$\text{Similarity}(q, x) = \sum_{i} \underbrace{\frac{\tilde{w}_i(q) \cdot s_i(q_i, x_i)}{\tilde{W}(q)} \cdot 100}_{\text{Positiver Beitrag } c_i\text{ (+pp)}} = 100\,\% - \sum_{i} \underbrace{\frac{\tilde{w}_i(q) \cdot (1 - s_i(q_i, x_i))}{\tilde{W}(q)} \cdot 100}_{\text{Abzug von 100\,\% } d_i\text{ (-pp)}}$$
- **Historischer Strategie-Konsens im Fenster `[Matched Lap, Matched Lap + 2]`:** Für jeden Top-$k$-Treffer wird im historischen Datensatz nachgeschlagen, ob derselbe Fahrer in diesem Rennen innerhalb von 2 Runden den Stint wechselte (`Stint > cur_stint`), welche Mischung er aufzog und wie sich seine Position 5 Runden später veränderte ($\Delta\text{Pos}_{+5}$).
- **Kalibrierte CBR-Confidence:** $C_{\text{CBR}} = 100 \cdot D_k \cdot (2 A_k - 1)$ aus mittlerer Top-$k$-Ähnlichkeit $D_k \in [0,1]$ und gewichtetem Mehrheitsanteil $A_k \in [0.5, 1.0]$.
- **Kontrast & Rangstabilität:** Benennt das Merkmal mit der größten Differenz $c_i^{(1)} - c_i^{(2)}$ zwischen Fall #1 und Fall #2 und prüft bei aktivem `3× SC/VSC`-Boost, ob Fall #1 auch ohne Boost in den Top-2 bliebe.

---

### 3.4 Kinematisches Pit-Window, 2D-Regimekarte & CRN-Rollout

1. **Kinematische Stint-Projektion (`compute_pit_window_and_tipping_points`):**
   Schreibt `Lap + k` und `Tire Age + k` über $k = 0 \dots 18$ Runden **synchron** fort und plottet den signierten Pit-Advantage-Perzentilwert in `[-100, +100]` (`> 0` = Boxenfenster offen) sowie die exakte Öffnungsrunde $L^*$ je Modell.
2. **2D-Strategie-Regimekarte (`Track Status × Tire Age`):**
   Zeigt für jedes der 4 RL-Modelle eine kompakte `3 × 10`-Matrix (`Green / VSC / Safety car` $\times$ `Tire Age 5..50`), um sofort sichtbar zu machen, ob ein Modell den günstigen SC/VSC-Boxenstopp erlernt hat.
3. **CRN-gepaarter Counterfactual Rollout (`compare_crn_rollouts`):**
   - Erzwingt auf der aktuellen Runde einmal `Stay out` (Zweig A) und einmal den besten Boxenstopp (Zweig B) und lässt anschließend die jeweilige Policy bis zur Zielflagge weiterfahren.
   - **Cross-Simulator-Check (Benjamin):** Testet Benjamins NN-Policy zusätzlich im RF-Simulator, um Simulator-Overfitting sichtbar zu machen.
   - **Common Random Numbers & Vektorisierung (Victor):** Da `RF+RL/f1_env_en.py` jede Runde 3 % Zufalls-SC/VSC würfelt, teilen sich Zweig A und Zweig B exakt dieselben 9 Zufalls-Seeds (`100..108`). Alle `2 × 9 = 18` Trajektorien werden als ein einziger Batch `(18, 23)` pro Runde durch `sim_rf` ausgewertet (mit `n_jobs = 1` zur Vermeidung von Thread-Pool-Overhead), wodurch der komplette 9-Seed-CRN-Rollout in **`~0,95 s`** statt `> 30 s` läuft.

---

### 3.5 Out-of-Sample Surrogate-Entscheidungsbäume (`_fit_surrogate_summary`)

Um globale `IF–THEN`-Regeln ohne Data Leakage und ohne die „96 %-Stay-out-Falle“ zu extrahieren:
- **Strikter Split:** Training auf $N_{\text{train}} = 900$ Zuständen aus `Split == "training"`, Evaluation auf $N_{\text{val}} = 600$ ungesehenen Zuständen aus `Split == "validation"` (`rl/data/master_race_splits_70_15_15.csv`).
- **Moderates Wurzel-Gewicht:** $w_c = \sqrt{N / (C \cdot N_c)}$ bei `max_depth = 3` und `min_samples_leaf = 20` — verhindert sowohl den reinen Mehrheitsklassen-Baum als auch den Precision-Kollaps extremer `balanced`-Gewichte.
- **Tatsächlich gemessene Out-of-Sample-Ergebnisse (600 held-out Validation-Zustände):**

| Modell | Val Pit Rate | Out-of-Sample Fidelity | Majority Baseline | Balanced Acc | Pit Precision | Pit Recall | Pit F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Benjamin · DQN (NN)** | `1.5 %` | `96.2 %` | `98.5 %` | `50.9 %` | `21.7 %` | `55.6 %` | `31.2 %` |
| **Benjamin · DQN (RF)** | `1.3 %` | `88.8 %` | `98.7 %` | `44.1 %` | `4.6 %` | `37.5 %` | `8.2 %` |
| **Victor · RF+RL** | `25.7 %` | `89.3 %` | `74.3 %` | `54.4 %` | `87.3 %` | `80.5 %` | `83.8 %` |
| **Our RL · Maskable PPO** | `11.7 %` | `86.5 %` | `88.3 %` | **`73.8 %`** | `44.0 %` | `57.1 %` | `49.7 %` |

**Wissenschaftliche Interpretation dieser Messwerte:**
- Benjamins Modelle sind extrem konservativ (`1.3–1.5 %` Pit-Rate im Validierungs-Sample), weshalb die rohe Gesamt-Fidelity (`96.2 %`) ohne `Majority Baseline (98.5 %)` und `Pit F1` trügerisch wäre.
- Victors Modell stoppt extrem häufig (`25.7 %` aller Runden!), folgt dabei aber einer sehr einfachen Regel (getrieben vom `+20`-Bonus ab Runde 6), weshalb ein Tiefe-3-Baum sein Verhalten mit `83.8 % Pit F1` sehr exakt abbildet.
- Unser `Maskable PPO` zeigt mit `73.8 % Balanced Accuracy` und `11.7 %` realistischer Pit-Rate das differenzierteste, am klarsten strukturierte Entscheidungsverhalten über alle Klassen hinweg.

---

## 4. Verifizierte Live-Benchmark-Ergebnisse (Referenzszenario)

Getestet am Referenzszenario **Spanish Grand Prix, Runde 20 / 66, Medium (Age 18), P5, Gap Ahead 1.4 s, Gap Behind 1.8 s, Green, Dry, 34 °C, 0 Stopps**:

| System | Empfehlung | Calibrated Certainty | Epistemische Stabilität | Automatisch aufgedeckte Diagnose |
| :--- | :--- | :---: | :--- | :--- |
| **Benjamin · DQN (NN)** | `Stay out` | `29.4 %` | `4/4 seeds agree` | `Gaps clamped by ref race (1.4/1.8s -> 1.4/2.9s)` |
| **Benjamin · DQN (RF)** | `Stay out` | `22.6 %` | `2/2 seeds agree` | `Gaps clamped by ref race (1.4/1.8s -> 1.4/2.9s)` |
| **Victor · RF+RL** | `Pit Medium` | `7.3 %` | `RF tree std ±1.32 pos` | `Reward-Bonus Driven (+20 FIA Rule-D bonus active)` |
| **CBR · Top-5** | `Stay out` | `98.2 %` | `Mean sim 98.2 %` | `0 % weighted pit share across top-5 cases` |
| **Our RL · Maskable PPO** | `Stay out` | `99.6 %` | `3/3 PPO seeds · DDQN=Stay out` | `Pit window opens cleanly on Lap 33` |

**Gemessene Laufzeiten (CPU):**
- Einmaliges Laden aller Modelle + JSON-Cache (`@st.cache_resource`): **`2,48 s`**
- Live-Auswertung aller 5 Systeme pro Klick (`+1 Lap` etc.): **`223,3 ms`**
- View 2 (Kinematische Projektion + 4× 2D-Strategiematrizen): **`68,6 ms`**
- View 3 (CRN-gepaarte Rollouts bis Rennende, nur bei Klick auf View 3): **`949,3 ms`**
- View 4 (Out-of-Sample Surrogate-Bäume aus Cache): **`< 5 ms`**

---

## 5. Code-Landkarte zum schnellen Nachvollziehen & Ändern

### `utils/xai.py`
| Funktion | Aufgabe | Wo anpassen, falls gewünscht? |
| :--- | :--- | :--- |
| `load_xai_resources()` | Lädt alle Modelle, Multi-Seed-Ensembles (`dqn_nn s0..s3`, `dqn_rf s0..s1`, `rl s42/101/202`) und `sim_rf.pkl` (`n_jobs=1`). | Falls später neue Seeds dazukommen, automatisch per `glob` erfasst. |
| `load_or_build_calibration()` | Berechnet oder lädt `xai_calibration_cache.json` (ECDF-Quantile + Out-of-Sample Surrogate-Trees). | `max_depth=3` oder Stichprobengröße (`900 / 600`) direkt dort änderbar. |
| `explain_dqn_decision()` | Lokale Q-Werte, Regen-Kollaps, Rule-Override, 2-Stufen-ECDF + Seed/RF-Stabilität, Gap-Clamping & Weltmodell-Peek. | Gewichtung `0.65 / 0.35` und OOD-Gate (`0.0 / 0.5 / 1.0`) klar in einem Block. |
| `explain_cbr_decision()` | Exakte CBR-Beiträge `c_i` & Abzüge `d_i`, `[Lap, Lap+2]`-Strategiekonsens, Kontrast #1 vs #2, Boost-Stabilität & $C_{\text{CBR}}$. | Fenstergröße `mlap + 2` oder `mlap + 5` für $\Delta\text{Pos}$ direkt änderbar. |
| `explain_our_rl_decision()` | Trianguliert `Maskable PPO`, `Dueling DDQN` ($V + \tilde{A}$) und `Human BC` + 3 Seeds + Action-Mask + 10-Runden-Sekundenbilanz. | Team-Standard (`"Ferrari"`) bei Bedarf an Cockpit-Dropdown koppelbar. |
| `compute_pit_window_and_tipping_points()` | Kinematische Projektion (`Lap+k & Age+k`) + 2D-Strategiematrizen (`Track Status × Tire Age`). | Horizont (`horizon = 18`) und Altersschritte (`range(5, 51, 5)`) dort anpassbar. |
| `compare_crn_rollouts()` | Deterministischer Benjamin-Rollout + Cross-Simulator-Check + vektorisierter 9-Seed-CRN-Rollout für Victor. | Anzahl CRN-Seeds (`k_seeds = 9`) direkt in einer Zeile änderbar. |

### `app/pages/explainability_overview.py`
- **Zeilen 1–195:** Schlanke Top-Leiste, `@st.dialog("Race Settings")` und kompaktes 3-Zeilen-Live-Cockpit (unverändert übersichtlich).
- **Zeilen 197–267:** Parallele Live-Auswertung aller 5 Systeme und kompakte **Zone 1** (5 nebeneinanderliegende Verdict- & Confidence-Karten + Konsenszeile).
- **Zeilen 269–366:** **Zone 2** mit `st.segmented_control` (4 Views). Durch die `if active_view == ...`-Verzweigung werden teurere Analysen (insbesondere CRN-Rollouts in View 3) **erst dann berechnet, wenn der Nutzer sie aktiv auswählt** — das Live-Cockpit bleibt dadurch dauerhaft flüssig.


---

## 6. v2-Whitebox-Upgrade (Professor-Review-Verbesserungen umgesetzt)

Nach dem kritischen Professor-Review der Übersichtsseite wurden folgende **6 Whitebox-Verbesserungen** sauber in `utils/xai.py` und `app/pages/explainability_overview.py` umgesetzt (weiterhin **0 Änderungen an Fremdcode**):

1. **Trennung von `Model Certainty` und `Input Status`:**
   - Gap-Clamping oder Trocken-Referenzrennen halbieren die Modell-Sicherheit nicht länger heimlich (`× 0.5` entfernt). Stattdessen trägt jede der 5 Karten zwei getrennte Signale: `Model Certainty (%)` mit `?`-Tooltip zur exakten Skala (`ECDF + Seeds`, `ECDF + RF-Bäume`, `PPO-Entropie + Seeds`, `CBR-Konsens`) und ein eigenes `Input: Exact / Clamped / Out-of-Domain`-Badge.
   - Direkt darüber fasst `summarize_consensus(...)` den 5-System-Konsens in **einem verständlichen Klartext-Satz** zusammen; oben rechts ergänzt ein platzsparendes `How to read`-Popover die 4 wichtigsten Leseregeln.
2. **1D-Counterfactual-Kipp-Punkte + farbige, regelkonsistente 2D-Matrizen (View 2, `554 ms`):**
   - Neue Tabelle *„What Would Flip Today's Decision?“* berechnet für jedes der 4 RL-Modelle die kleinste einzelne Änderung am aktuellen Zustand (`Tire Age`, `Track Status`, `Position`), die `STAY ↔ PIT` kippt (z. B. `Our RL (PPO)` auf Spanien Runde 20: kippt ab `Age 28 (+10 laps)` oder sofort bei `Safety car`).
   - Die `3 × 10`-Strategiematrizen (`Track Status × Tire Age`) respektieren jetzt über `_effective_benjamin_action()` exakt `env.action_valid` & FIA Regel D und sind farbig hervorgehoben (**Grün = `STAY`**, **Korallrot = `PIT`**).
3. **Lap-by-Lap-Verlaufskurve & `Our RL` im What-If Rollout (View 3):**
   - `compare_crn_rollouts()` integriert nun auch `Our RL · PPO` über `simulate_forward_roadmap(..., forced_first_action=0 / best_pit)` (5 vollständige Zeilen) und plottet zusätzlich den **Runden-für-Runden-Positionsverlauf** (`Stay Out` vs. `Box Now`), sodass Rückfall nach dem Stopp und anschließende Aufholjagd visuell greifbar werden.
4. **Exakter CBR-Boost-Stabilitätstest & Top-2-Abzüge (View 1):**
   - `rank_stable` ändert die Query bei Safety Car nicht mehr auf `"Green"`, sondern hebt den internen `3×`-Boost von `utils/cbr.py` mathematisch exakt über `weights["IncidentStatus"] / 3.0` auf.
   - Zusätzlich nennt die CBR-Karte in Klartext die Top-2-Abzüge von 100 % (*„Why not 100 %? RaceProgress (−0.6 pp), TrackTemp (−0.4 pp)“*).
5. **Treue Simulator-Physik für `Our RL` (`_rl_state_with_physics`):**
   - `clean_pace_delta`, `stint_deg_trend` und der 10-Runden-Reifenvorteil werden direkt über `sim.tire_pace_delta(...)` aus `rl/simulator.py` berechnet (keine Daumenregel `0.08` mehr; `SC/VSC`-Rabatt nur bei realem `VSC / SC / Red flag`).
6. **Sprechende Surrogate-Regeln & ehrlicher Zuverlässigkeits-Check (View 4, Cache `version = 2`, `1.200 Train / 700 Val`):**
   - Kryptische Codes (`CompoundIdx <= 1.5`) wurden durch Klartext-Regeln ersetzt (`Tire == Soft`, `Tire == Hard`, `Track is SC/VSC`, `Rule D satisfied`).
   - Aktuelle Out-of-Sample-Kennzahlen (700 Validation-Zustände):
     - `Our RL · Maskable PPO`: **Balanced Acc `75.1 %`, Pit F1 `59.4 %` (`Reliable`)**
     - `Victor · RF+RL`: **Balanced Acc `55.0 %`, Pit F1 `83.8 %` (`Reliable`)**
     - `Benjamin · DQN (NN / RF)`: **Pit Rate `1.6 % / 1.3 %`, Pit F1 `15.4 % / 11.6 %` (`Low — Warnbanner aktiv`)**

7. **On-Demand Scenario-SHAP-Momentaufnahme (`explain_scenario_shap_snapshot`, `273 ms`):**
   - Berechnet auf Knopfdruck (Toggle in View 1, bremst Live-Klicks nicht) **gepaarte antithetische Permutations-SHAP-Werte** (`8` Paare = `16` Permutationen mit identischer Background-Zeile pro Paar, `seed = 42`, **100 % deterministisch** & exakte Teleskop-Additivität) über die **8 physikalisch konsistenten Cockpit-Hebel** (`Lap`, `Tire Age`, `Compound`, `Track Status`, `Position`, `Stops & Rule D`, `Gaps`, `Track Temp`).
   - Kontrastiert gegen `16` reale F1-Referenzrunden (`12` Green + `4` SC/VSC) ausschließlich für die **4 RL-Modelle** (CBR behält seine exakte analytische Zerlegung) und normiert pro Modell auf signierte `%`-Anteile (`Signed Share (%)`) für einen fairen Skalenvergleich neben `Base -> Current`.


---

## 7. v3-Finalisierung: Fokus auf die 4 aktiven IDSS-Systeme & Benjamins `env.step(0)`-Korrektur

Um die Übersichtsseite 100 % konsistent zur App-Navigation (`app/app.py`) zu halten und die durch Benjamins Hinweis entdeckte `reset_live()`-Anlaufrunde sauber abzubilden, wurde das System auf die **4 aktiven Modelle** fokussiert (`Benjamin · DQN (NN)`, `Benjamin · DQN (RF)`, `CBR · Top-k`, `Our RL · Maskable PPO` — Victors separates, nicht in `app.py` eingebundenes `RF+RL` wurde entfernt):

1. **Geplante Stopp-Runde auf den Benjamin-Karten (Zone 1):**
   - `explain_dqn_decision()` ruft jetzt direkt `dqn_advisor.recommend(env, model)` auf und zeigt die geplante Stopp-Runde prominent direkt unter `Stay out` (z. B. **`Next stop: Lap 38 -> HARD (in 13 laps)`** bzw. bei `Tire Age = 60`: **`Next stop: Lap 26 -> HARD (in 1 lap)`** inkl. Hinweis `Boxes next lap (reset_live starts with stint_gap=0 on lap 0)`). Damit stimmt die Übersicht 1:1 mit Benjamins eigener DQN-Seite überein.
2. **Echtes `env.step(0)`-Vorwärtsrollen im Pit-Window (View 2, `354 ms`):**
   - Statt `reset_live()` für jede zukünftige Runde `k = 0..20` neu aufzurufen (was `stint_gap` künstlich auf `0.0` eingefroren hatte), rollt `compute_pit_window_and_tipping_points()` Benjamins `env_nn` und `env_rf` real über `env.step(0)` vorwärts.
   - **Verifiziertes Ergebnis (Spanien Runde 25, Medium Age 18, P5, Green):** Alle drei RL-Modelle treffen das Boxenfenster innerhalb von 2 Runden (**`Benjamin NN: Lap 38`**, **`Benjamin RF: Lap 37`**, **`Our RL (PPO): Lap 36`**)!
3. **Ehrliche 3-Stufen-Klassifikation in 1D-Kipp-Punkten & 2D-Matrizen:**
   - Unterscheidet für Benjamin transparent **`PIT`** (sofort, Korallrot), **`PIT (+1L)`** (direkt nach 1 Warmup-Runde mit aktivem `stint_gap`, Amber) und **`STAY`** (Grün). In der 2D-Matrix ist der Safety-Car-/VSC-Effekt nun sofort sichtbar (Benjamin NN kippt unter `Green` bei `Age 50 [+1L]`, unter `VSC` bei `Age 45` und unter `Safety car` bereits bei `Age 35`).
4. **Geschwindigkeits- & Minimalitäts-Gewinn (Cache `version = 3`):**
   - Einmalige Kalibrierung (`1.200 Train / 700 Val`): **`2,78 s`** (10× schneller, null `sklearn`-Warnungen).
   - View 2 (`Pit-Window + 1D Tipping + 3× 2D Maps`): **`353,5 ms`**.
   - View 3 (`4 Rollouts + 42-Runden-Positionsverlauf`): **`466,2 ms`** (7,6× schneller).
   - View 1 On-Demand `Scenario-SHAP` (3 RL-Modelle): **`234,6 ms`**.
5. **Hinweis nach späterem `git pull` von `origin/main`:**
   - Sobald ihr Benjamins auf dem 70/15/15-Split neu trainierte Modelle aus `origin/main` hereinholt, einfach einmal **`utils/xai_calibration_cache.json` löschen** — beim nächsten App-Start kalibriert sich der Cache in `~2,8 s` vollautomatisch auf die neuen Gewichte!
