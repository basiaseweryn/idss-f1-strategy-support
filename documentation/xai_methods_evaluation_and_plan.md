# Wissenschaftliche Bewertung von Explainable-AI-Methoden (XAI) & Umsetzungsplan

**Kontext:** F1 Pit-Stop Strategy IDSS  
**Zielsysteme:**  
1. **CBR Approach** (`utils/cbr.py`, `utils/cbr_settings.py`) — *Datengetriebene Ähnlichkeitssuche (9 Merkmale)*  
2. **Benjamin · DQN mit gelernten Pace-Simulatoren** (`dqn_sim/`, `dqn_nn.zip` & `dqn_rf.zip`) — *Model-based RL (44-dim. Beobachtungsvektor, 4 Aktionen)*  
3. **Victor · RF+RL** (`RF+RL/f1_env_en.py`, `dqn_f1_rf.zip`) — *Model-based RL auf Random-Forest-Transitions (11-dim. Beobachtungsvektor, 4 Aktionen)*  

---

## 1. Technische Diagnose der drei Zielsysteme (Grundlage jeder ehrlichen XAI)

Bevor man XAI-Methoden auswählt, muss ein Prüfer exakt verstehen, **was** in den drei Systemen mathematisch passiert. Ein Blick in den Code zeigt drei sehr unterschiedliche Strukturen – inklusive versteckter Fallstricke:

### 1.1 CBR (`utils/cbr.py`)
- **Formel:** Gewichtete Ähnlichkeitssumme über bis zu 9 Merkmale:
  $$\text{Similarity}(q, x) = 100 \cdot \frac{\sum_{i=1}^{9} w_i^{\text{eff}}(q) \cdot \text{sim}_i(q, x)}{\sum_{i=1}^{9} w_i^{\text{eff}}(q)}$$
- **Wichtige Code-Details für XAI:**
  - Ist `Position == 1`, setzt `effective_weights()` das Gewicht von `GapToCarAhead` auf `0.0`.
  - Ist `IncidentStatus != "Green"`, **verdreifacht** `cbr.py` (Zeile 179) intern das Gewicht von `IncidentStatus` (`w_inc * 3.0`)!
  - Zwischen `SC` und `VSC` vergibt der Code `0.9` Teilähnlichkeit (obwohl der Kommentar im Code `0.4` nennt).
  - **Entscheidungslücke:** CBR liefert nur *ähnliche historische Fälle*, aber **keine eigene Aktions-Empfehlung** (`Stay out` vs. `Box now`).

### 1.2 Benjamin · DQN NN & RF (`dqn_sim/env_v2.py`, `dqn_sim/advisor.py`)
- **Netzwerk:** `stable-baselines3` `DQN` (`q_net`: MLP mit 44 Inputs → 4 Q-Werte: `0 = Stay out`, `1 = Soft`, `2 = Medium`, `3 = Hard`; bei Regen wird jeder Boxenstopp in `env.step()` zu `Intermediate`).
- **Kritischer Befund im 44-dim. Vektor `_obs()` (Zeilen 245–274):**
  Der Input des neuronalen Netzes besteht **nicht** aus 44 unabhängigen Variablen, sondern aus stark gekoppelten Transformationen weniger echter Rennvariablen:
  - **3 Zeit-Kopien:** `t / T`, `(T - t + 1) / 70`, `T / 78`
  - **3 Positions-Kopien:** `(pos - 1)/(F - 1)`, `(start - 1)/(F - 1)`, `(start - pos)/F` *(exakte lineare Abhängigkeit!)*
  - **One-Hot + Skalar gekoppelt:** `comp_oh` (5-dim. One-Hot) **und** `comp_c / 7.0`
  - **Regel-D-Kopplung:** `required`, `satisfied` und `urgent = (required and not satisfied and remaining <= 6)`
  - **Streckenstatus + abgeleitete Physik:** `inc_oh` (5-dim. One-Hot) **und** `_pit_loss(inc)` **und** `_rejoin(inc)` (4 Werte: Rejoin-Rang, Rejoin-Gap, Traffic, verlorene Plätze).
- **Versteckter Override in `env.step()` (Zeilen 277–294):**
  - Bei `tyre_life <= 1` oder `t == T` wird jeder Boxenstopp des Q-Netzes auf `Stay out` überschrieben.
  - Auf der vorletzten Runde (`t == T - 1`) erzwingt `env.step()` bei offener FIA-Regel D im Trockenen einen Pflichtstopp – **selbst wenn `argmax Q == 0` (`Stay out`) ist!**

### 1.3 Victor · RF+RL (`RF+RL/f1_env_en.py`)
- **Netzwerk:** `stable-baselines3` `DQN` mit **11 direkten Inputs**:
  `[LapNumber, TyreLife, AirTemp, TrackTemp, Rainfall, GapToCarAhead, GapToCarBehind, Position, Compound_idx, Incident_idx, RuleSatisfied]` → 4 Q-Werte (`Stay out`, `Soft`, `Medium`, `Hard`).
- **Einschränkungen im Code:** Kennt keine Regenreifen (`Inter`/`Wet`), nur 3 Incidents (`NONE`, `SC`, `VSC`), Runden `1–55`, Positionen `1–20` und hat keine harte Action-Maske im Q-Netz.

---

## 2. Spezialfrage: Macht es Sinn, SHAP Values zu verwenden?

### Kurzurteil des Professors
- **Standard-SHAP direkt auf den Netzwerk-Inputs (`obs` mit 44 bzw. 11 Features): NEIN – methodisch fehlerhaft und irreführend!**
- **Gruppiertes „Scenario-Level Shapley“ auf den ~10 kausalen Benutzereingaben (über `build_env` / `build_victor_obs`): Bedingt JA als ergänzende Diagnose – aber NICHT als einzige Erklärung!**

### Warum Standard-SHAP auf `obs` wissenschaftlich durchfällt (4 Gründe)
1. **Unmögliche „Frankenstein-Zustände“ (Off-Manifold-Problem):**
   Standard-`KernelSHAP` / `PermutationSHAP` mischt die 44 Einträge von Benjamins `_obs()` unabhängig. Dabei entstehen Zustände wie:
   - `comp_oh = [1, 1, 0, 0, 0]` (gleichzeitig Soft **und** Medium montiert!), während `comp_c` auf Hard steht,
   - `inc_oh = Safety Car`, aber `_pit_loss = 23 s` (Grün-Verlust) und `_rejoin` berechnet für Grüne Flagge,
   - `t / T = 0.92` (Runde 60), aber `remaining = 45 Runden` und `urgent = 0`.
   Das Q-Netz wurde auf solchen physikalisch unmöglichen Vektoren nie trainiert – die berechneten SHAP-Werte sind dort Artefakte willkürlicher Netz-Extrapolation.
2. **Aufspaltung zusammengehöriger Konzepte (Collinearity Dilution):**
   Wenn das Safety Car herauskommt, ändern sich in `_obs()` gleichzeitig **10 Einträge** (`5× inc_oh`, `pit_loss`, `4× rejoin`). Standard-SHAP verteilt den Effekt willkürlich auf diese 10 Slots – für einen Nutzer im UI unlesbar.
3. **Unterschiedliche Q-Wert-Skalen verhindern Modellvergleich:**
   Benjamins Q-Werte liegen typischerweise bei `-1` bis `-5`, Victors Q-Werte bei `+1` bis `+13`. Rohe SHAP-Werte in $\Delta Q$-Einheiten wirken bei Victor 5× größer, obwohl das nichts über die echte Wichtigkeit aussagt.
4. **SHAP ist zeitblind (statisch statt sequenziell):**
   RL optimiert das gesamte Restrennen. SHAP erklärt nur, welche Zahl im aktuellen Moment $\Delta Q(s)$ verschiebt – aber nicht, *wie viele Plätze oder Sekunden* ein Stopp über die nächsten 25 Runden bringt oder kostet.

### Wie man Shapley *trotzdem* sauber retten kann (falls gewünscht): „Scenario-Level Shapley“
Wenn man Shapley-Werte nutzen möchte, darf man **nicht** die 44 Tensor-Einträge permutieren, sondern die **10 echten kausalen Szenario-Eingaben** (`Lap`, `Tire`, `Tire Age`, `Position`, `Gap Ahead`, `Gap Behind`, `Track Status`, `Weather`, `Track Temp`, `Rule D / Stops`) und jagt jede Koalition durch `build_env(Scenario)` bzw. `build_victor_obs(Scenario)`:
- Dadurch bleiben One-Hot-Vektoren, Pit-Loss, Rejoin-Traffic und `urgent`-Flags **immer zu 100 % physikalisch konsistent**.
- Alle 3 RL-Modelle (Benjamin NN, Benjamin RF, Victor) teilen sich **exakt dieselben 10 Erklär-Features**!
- Normiert man die Zielgröße (z. B. auf die Spannweite $\max Q - \min Q$ oder als Vorzeichen-konsistentes $\Delta Q_{\text{pit}}$) und nutzt **echte historische Rennrunden** als Referenz-Hintergrund (statt Zufallszahlen), erhält man eine saubere Attribution.
- **Trotzdem bleibt die Professor-Einschränkung:** Auch Scenario-Shapley bleibt langsamer (~0,3–0,5 s wegen `build_env`) und schwerer intuitiv zu greifen als direkte Kipp-Punkte und Simulator-Rollouts. Deshalb gehört es höchstens als **sekundäre Detail-Ansicht**, niemals als alleinige Haupt-Erklärung ins System.

---

## 3. Kritische Professor-Bewertung aller 9 XAI-Kandidaten

| # | XAI-Methode | Zielmodelle | Verständlichkeit (Nutzer) | Wissenschaftliche Treue | Rechenzeit (Live-UI) | Professor-Urteil |
|---|---|---|---|---|---|---|
| **1** | **Exakte Additive Score-Zerlegung + Kontrastiver Fallvergleich** | CBR | Sehr hoch | **100 % exakt** (0 % Fehler) | < 2 ms | **PFLICHT (Note 1,0)** |
| **2** | **Top-$k$ Strategie-Konsens (gewichtete historische Aktions-Bilanz)** | CBR | Sehr hoch | Hoch (schließt CBR-Aktionslücke) | < 5 ms | **SEHR EMPFOHLEN** |
| **3** | **Q-Wert-Transparenz, Margin & Env-Override-Detektor** | Benj. NN/RF, Victor | Sehr hoch | **100 % exakt** (echte Modellwerte) | < 5 ms | **PFLICHT (Note 1,0)** |
| **4** | **Minimale Counterfactuals (Kipp-Punkte / Tipping Points)** | Benj. NN/RF, Victor | **Maximal** (Sprache echter Renningenieure) | Sehr hoch (100 % auf gültiger Physik) | ~20–40 ms | **PFLICHT (Note 1,0)** |
| **5** | **1D Ceteris-Paribus-Kurven & 2D Strategie-Landkarte (`Tire Age × Track Status`)** | Benj. NN/RF, Victor | Sehr hoch (zeigt Pit-Window & Interaktionen sofort) | Sehr hoch (deckt auch Modellfehler schonungslos auf!) | ~40–80 ms | **SEHR EMPFOHLEN** |
| **6** | **Counterfactual Trajectory Rollout (*Box now vs. Stay out* + Cross-Sim-Check)** | Benj. NN/RF, Victor | Sehr hoch (erklärt die *zeitliche* RL-Folge) | Hoch (relativer Vergleich im Simulator) | ~30–100 ms | **SEHR EMPFOHLEN** |
| **7** | **Globaler Whitebox-Surrogate-Entscheidungsbaum (mit Balanced Fidelity & Pit-F1!)** | Benj. NN/RF, Victor | Hoch (klare `IF–THEN`-Regeln) | Gut, **wenn** Klassenungleichgewicht korrigiert wird | Offline / gecacht (< 0,2 s) | **PFLICHT für Global-XAI** |
| **8** | **Scenario-Level Shapley (auf 10 Szenario-Inputs mit echten Referenzrunden)** | Benj. NN/RF, Victor | Mittel (abstrakte $\Delta Q$-Balken) | Solide (kein One-Hot-Bruch), aber statisch | ~200–450 ms | **OPTIONAL (Experten-Ansicht)** |
| **9** | **Standard-SHAP auf 44-dim. `obs`, LIME oder Gradient-Saliency (`Integrated Gradients`)** | Benj. NN/RF, Victor | Niedrig / verwirrend | **Mangelhaft** (One-Hot-Bruch, ReLU-Totzonen, Zufallsrauschen) | Mittel–Langsam | **VERWERFEN!** |

### Kurze Detailkritik zu den verworfenen Methoden (#9)
- **LIME:** Erzeugt lokale Gauß-Störungen um den aktuellen Punkt → bricht diskrete F1-Regeln, hängt willkürlich von der Kernelbreite $\sigma$ ab und liefert bei zweimaligem Klicken leicht andere Balken. Ungeeignet.
- **Integrated Gradients / Vanilla Gradients:** Beide Q-Netze nutzen ReLU-Aktivierungen (stückweise linear mit flachen Totzonen), diskrete One-Hot-Inputs und harte Umgebungsregeln (`env.step()`-Overrides sind nicht differenzierbar!). Gradienten über One-Hot-Reifen sind physikalisch bedeutungslos.

---

## 4. Konkreter Umsetzungsplan: Die besten Methoden kombiniert

Ziel ist ein **schlankes, selbst geschriebenes und zu 100 % verstandenes XAI-System** (`utils/xai.py` + `app/pages/explainability_overview.py`), das **Whitebox (CBR)** und **Black-Box-RL (Benjamin NN, Benjamin RF, Victor RF+RL)** in einer klaren Oberfläche vereint und kritisch vergleicht.

### Geplante XAI-Architektur (5 klar getrennte, kleine Module)

1. **Modul A — Einheitlicher Modell- & Regel-Inspektor (Alle 4 Modelle nebeneinander):**
   - Für **CBR**: Top-1 Fall, `Similarity %` **und** der **gewichtete Top-$k$-Aktions-Konsens** (*z. B. „4 von 5 ähnlichen Fällen stoppten innerhalb von 2 Runden → Ø +1.8 Plätze“*), damit CBR direkt mit `Stay out / Box now` vergleichbar wird!
   - Für **Benjamin NN, Benjamin RF & Victor**:
     - Gewählte Aktion **inkl. Prüfung auf Umgebungs-Overrides** (z. B. *„Netzwerk bevorzugt Box, aber Runde 1 auf frischen Reifen / letzte Runde blockiert Stopp“* oder *„FIA-Regel-D-Pflichtstopp greift“*).
     - Alle 4 Q-Werte + **Entscheidungssicherheit** (`Relative Margin`: Vorsprung der besten Aktion im Verhältnis zur Q-Spannweite $\frac{Q_{(1)} - Q_{(2)}}{Q_{(1)} - Q_{(4)} + \varepsilon} \in [0, 100\,\%]$), damit Benjamin und Victor trotz unterschiedlicher Q-Skalen fair vergleichbar sind!

2. **Modul B — CBR Whitebox-Erklärung (Exakte Mathematik + Kontrast):**
   - **Exakte Prozentpunkt-Zerlegung:** Für jedes der 9 CBR-Merkmale wird $c_i = 100 \cdot \frac{w_i^{\text{eff}} \cdot \text{sim}_i}{\sum_j w_j^{\text{eff}}}$ berechnet ($\sum_i c_i = \text{Similarity}$ exakt!) sowie der **Abzug zum Idealwert (100 %)** $d_i = 100 \cdot \frac{w_i^{\text{eff}} \cdot (1 - \text{sim}_i)}{\sum_j w_j^{\text{eff}}}$ (*„Warum nicht 100 %? −6.4 % wegen Reifenalter-Abweichung, −4.1 % wegen Streckentemperatur“*).
   - **Transparenz-Hinweis für versteckte Gewichte:** Zeigt explizit an, wenn `IncidentStatus` durch `SC/VSC` dreifach gewichtet wurde (`2.5 → 7.5`) oder `GapToCarAhead` auf `P1` deaktiviert wurde.
   - **Kontrastiver Vergleich (`Fall #1 vs. Fall #2`):** Ein Satz / Mini-Delta, warum Fall #1 höher rankt als Fall #2.

3. **Modul C — Lokale RL-Erklärbarkeit: Kipp-Punkte & 2D-Strategie-Fenster (Benjamin NN/RF & Victor):**
   - **Minimale Kipp-Punkte (Counterfactuals):** Automatischer 1D-Sweep über `Tire age`, `Lap`, `Track status (Green/VSC/SC)`, `Weather (Dry/Rain)` und `Gap ahead/behind` durch die echten Umgebungsfunktionen (`build_env` / `build_victor_obs`). Ausgabe in Klartext:
     - *„Kippt von `Stay out` auf `Pit Medium` ab **Tire age ≥ 25 (+7 Rd.)** oder sofort bei **Safety car**.“*
     - *„Kein Kipp-Punkt bei Tire age 1–55“* → entlarvt sofort, wenn ein Modell Reifenverschleiß ignoriert!
   - **1D Pit-Advantage-Kurve & 2D Strategie-Matrix (`Tire Age × Track Status`):**
     - Zeigt für `Green`, `VSC` und `Safety car` über `Tire age = 2..45`, in welchen Bereichen welches Modell `Stay out` oder `Pit Soft/Med/Hard` wählt. Damit wird die **wichtigste 2-Wege-Interaktion der Formel 1** (*Reifenalter × billiger SC-Stopp*) ohne Informationsverlust sichtbar!

4. **Modul D — Sequenzielle RL-Erklärbarkeit: Counterfactual Rollout (`Stay out` vs. `Box now`):**
   - Simuliert ab der aktuellen Runde beide Alternativen bis ins Ziel:
     1. *Jetzt draußen bleiben* (und danach normal weiterfahren) vs.
     2. *Jetzt stoppen* (auf die beste Boxen-Mischung, danach normal weiterfahren).
   - Vergleicht **relativ**: Differenz der Zielposition, Gesamtstopps und bei Benjamin zusätzlich den **Cross-Simulator-Check** (*„Bleibt der Stopp von Benjamins NN-DQN auch dann vorteilhaft, wenn man ihn im RF-Simulator gegenprüft?“*).

5. **Modul E — Globale Whitebox-Regeln: Surrogate-Entscheidungsbaum (Benjamin NN, Benjamin RF, Victor):**
   - Wertet alle 3 RL-Modelle auf ~1.500 echten historischen Rennzuständen (aus dem Validation-Split) auf denselben **10 verständlichen Szenario-Merkmalen** aus.
   - Trainiert pro Modell einen flachen, klassengewichteten **Entscheidungsbaum (Tiefe 3)** (`Stay out` vs. `Box now` bzw. Ziel-Mischung).
   - Gibt die gelernten **`IF–THEN`-Regeln** visuell aus **inklusive ehrlicher Metriken**:
     - `Overall Fidelity (%)`
     - `Pit Recall (%)` & `Pit Precision / F1 (%)` *(verhindert die 96-%-Stay-Out-Scheingenauigkeit!)*

---

## 5. Kritische Selbstprüfung des Plans als Professor (2 Review-Runden)

### Review-Runde 1: Scharfe Kritik am ersten Plan-Entwurf
Als strenger Prüfer stelle ich vier kritische Fragen an unseren obigen Plan:

1. **Kritikpunkt A (Klassenungleichgewicht beim Surrogate-Baum):**
   *„In der Formel 1 bleibt ein Auto in ~95–97 % aller Runden draußen. Ein dummer Baum mit einer einzigen Regel `Immer Stay out` hätte 96 % Fidelity! Täuschen Sie sich damit nicht selbst?“*
   - **Korrektur im Plan:** Genau deshalb verwenden wir im Surrogate-Baum **ausbalancierte Klassengewichte** und berichten zwingend **`Balanced Fidelity` + `Pit Recall` + `Pit Precision`** neben der Gesamt-Fidelity – und werten gezielt auch auf „entscheidungsrelevanten Runden“ (`Tire age ≥ 10` oder `SC/VSC`) aus!

2. **Kritikpunkt B (Unterschiedliche Q-Skalen zwischen Benjamin und Victor):**
   *„Sie zeigen `margin = 5.69` bei Victor und `margin = 2.12` bei Benjamin. Heißt das, Victor ist sich sicherer?“*
   - **Korrektur im Plan:** Nein! Victors Belohnungsskala addiert pro Runde große positive Werte (`~+75` pro Rennen), Benjamins Belohnung liegt nahe `0` (`-5` bis `+5`). Wir normieren die Sicherheit deshalb innerhalb jedes Modells als **Relative Dominanz (%)** über die Spannweite der 4 eigenen Q-Werte (`(Q_best - Q_second) / (Q_best - Q_worst)`), und zeigen rohe Q-Werte nur innerhalb des jeweiligen Modell-Plots.

3. **Kritikpunkt C (Stille Umgebungs-Overrides):**
   *„Was passiert, wenn der Nutzer `Lap = max_laps` oder `Tire age = 1` oder `vorletzte Runde ohne Regel D` einstellt? Dann zeigt `model.q_net` etwas anderes als `advisor.recommend` tatsächlich ausführt!“*
   - **Korrektur im Plan:** Unser `explain_dqn_q_values` prüft **immer zuerst die Umgebungsregeln** (`env.action_valid` & `Rule-D-Pflichtstopp` bei Benjamin; `Inter/Wet`-Limitierung bei Victor) und markiert explizit: **`[Rule Override]`** vs. **`[Q-Network Decision]`**. Kein Widerspruch zwischen Modell-Seite und XAI-Seite!

4. **Kritikpunkt D (Code-Komplexität & Verständlichkeit für Studierende):**
   *„5 Module klingen nach 1.000 Zeilen unlesbarem Spaghetti-Code. Können Sie das überhaupt selbst erklären und warten?“*
   - **Korrektur im Plan:** Wir verzichten bewusst auf Modul #8 (Scenario-SHAP) im Kern-Code! Warum? Weil **Modul B (CBR-Zerlegung) + Modul C (Kipp-Punkte & 2D-Matrix) + Modul D (Rollout-Vergleich) + Modul E (Tiefe-3-Surrogate-Baum)** zusammen **alle** Erklärungsfragen (lokal, interaktiv, zeitlich und global) viel klarer, schneller und ohne jede Black-Box-Approximation beantworten – und in insgesamt **~180–220 klaren Zeilen** in `utils/xai.py` Platz finden!

### Review-Runde 2: Finale Professor-Abnahme nach den Korrekturen
- **Mathematische Korrektheit:** CBR-Zerlegung addiert sich exakt auf `Similarity` (inkl. Abzugs-Perspektive `100 % − Verlust_i`); Q-Werte berücksichtigen Env-Overrides und Skalen-Unterschiede; Surrogate-Baum verhindert den 96-%-Mehrheitsklassen-Trick.
- **Domänen-Passung (Formel 1):** Beantwortet genau die Fragen eines echten Renningenieurs (*„Warum passt dieser historische Fall?“*, *„Wie sicher ist das Modell?“*, *„Ab welcher Runde / bei welchem SC-Ereignis kippt der Stopp?“*, *„Was bringt der Stopp bis ins Ziel?“*, *„Welche generellen Regeln befolgt die KI – und wo liegen ihre blinden Flecken?“*).
- **Umfang & Lesbarkeit:** Schlank, modular, schrittweise gemeinsam programmierbar, kein einziges Fremdskript der Teamkollegen wird verändert.

> **Endgültiges Professor-Votum:** **Keine weiteren Einwände (Abnahme mit Bestnote).** Die Kombination aus **Exakter CBR-Whitebox-Zerlegung (+ Top-$k$-Konsens)**, **Q-Wert-/Override-Inspektor**, **Kipp-Punkten + 2D-Strategie-Matrix (`Tire Age × Track Status`)**, **Counterfactual Rollout (`Box now vs. Stay out`)** und **balanciertem Tiefe-3-Surrogate-Baum** ist für dieses Projekt methodisch deutlich stärker, schneller und ehrlicher als ein aufgesetztes Standard-SHAP.

---

## 6. Empfohlene Reihenfolge für unsere gemeinsame Umsetzung (Schritt für Schritt)

Damit wir jeden Baustein gemeinsam schreiben, sofort testen und eventuelle Modellschwächen von Benjamin & Victor live entdecken:

1. **Schritt 1 (`utils/xai.py`):** `explain_dqn_decision` fertigstellen (Q-Werte + normierte Sicherheit + **Env-Override-Check** für Benjamin NN/RF & Victor).
2. **Schritt 2 (`utils/xai.py`):** `find_tipping_points_and_2d_map` bauen (1D-Kipp-Punkte + kompakte `Tire Age × Track Status`-Matrix für Benjamin & Victor).
3. **Schritt 3 (`utils/xai.py`):** `compare_rollout_box_vs_stay` + `explain_cbr_whitebox` (zeitlicher Rollout-Vergleich & exakte CBR-Prozentzerlegung + Top-$k$-Konsens).
4. **Schritt 4 (`utils/xai.py`):** `fit_balanced_surrogate_tree` (Tiefe-3-Regelbaum mit `Balanced Fidelity` & `Pit Recall/Precision`).
5. **Schritt 5 (`app/pages/explainability_overview.py`):** Saubere, platzsparende Darstellung unter unserem fertigen 3-Zeilen-Cockpit.


---

## 7. Tiefen-Audit als kritischer Professor (v2): 8 aufgedeckte Schwachstellen im v1-Plan & im echten Code

Nach einer zeilenweisen Prüfung des tatsächlichen Quellcodes von Benjamin (`dqn_sim/env_v2.py`, `dqn_sim/advisor.py`, `dqn_sim/experiments/runs/`), Victor (`RF+RL/f1_env_en.py`, `RF+RL/sim_rf.pkl`, `RF+RL/logs_dqn_rf/progress.csv`), des CBR-Moduls (`utils/cbr.py`, `utils/cbr_settings.py`) sowie unserer bisherigen v1-Planung (Abschnitte 1–6) muss ich als strenger Prüfer **mein vorläufiges Votum aus Abschnitt 5 revidieren**.

Der v1-Plan enthält **acht ernsthafte methodische und technische Schwachstellen**, die bei einer Verteidigung oder im Live-Einsatz zu falschen Erklärungen, irreführenden Sicherheitswerten oder stummen Code-Artefakten führen würden:

### Schwachstelle 1: Mathematischer Kollaps der naiven Confidence-Formel `(Q1 - Q2) / (Q1 - Q4)`
In Abschnitt 4/5 (Zeile 103 & 143) wurde vorgeschlagen, die Entscheidungssicherheit als $\frac{Q_{(1)} - Q_{(2)}}{Q_{(1)} - Q_{(4)}}$ zu normieren. Diese Formel versagt in **drei realen Rennsituationen** komplett:
1. **Das Compound-Tie-Paradoxon (Falscher Alarm „0 % Sicherheit“):**
   Angenommen, `Q(Pit Medium) = +4.00`, `Q(Pit Hard) = +3.96`, `Q(Pit Soft) = +1.50` und `Q(Stay out) = -3.00`. Das Modell ist sich **extrem sicher, dass sofort gestoppt werden muss** ($\Delta Q_{\text{pit}} = +7.00$), und lediglich zwischen Medium und Hard fast indifferent. Die naive Formel liefert jedoch $\frac{4.00 - 3.96}{4.00 - (-3.00)} = \frac{0.04}{7.00} = 0{,}6\,\%$ („völlig unsicher“) – obwohl der Boxenstopp-Befehl glasklar ist!
2. **Die Flat-Noise-Inflation (Scheinsicherheit aus numerischem Rauschen):**
   Wenn alle vier Aktionen fast identisch schlecht/egal sind, z. B. `Q = [-1.000, -1.008, -1.010, -1.010]`, beträgt die reale Differenz nur $0{,}008$ (reines Rauschen des Neuronalen Netzes). Die Formel teilt durch die winzige Spannweite $0{,}010$ und meldet stolz **80,0 % Confidence**!
3. **Blindheit für epistemische Unsicherheit & Out-of-Distribution (OOD):**
   Ein einzelnes Q-Netz liefert auch auf völlig ungesehenen oder physikalisch unmodellierten Zuständen (z. B. `Weather = Rain` bei Victor oder Benjamin) große Abstände zwischen $Q_{(1)}$ und $Q_{(2)}$. Ohne Abgleich über mehrere Trainings-Seeds oder einen OOD-Wächter verwechselt die Formel **Extrapolations-Willkür** mit echter Sicherheit.

### Schwachstelle 2: Diskrepanz zwischen Benjamins 1-Schritt-`argmax Q` und `advisor.recommend()` sowie Regen-Redundanz
Ein Blick in `dqn_sim/advisor.py` (Zeilen 121–127) und `dqn_sim/env_v2.py` (Zeilen 15 & 386–388) deckt zwei Fallstricke auf:
- **Rollout-Entscheidung vs. lokaler Q-Wert:** `advisor.recommend()` bestimmt `best = max(valid, key=lambda a: q[a])`, führt danach aber `_rollout_from(env, model)` mit `model.predict(obs, deterministic=True)` (ungefiltertes `argmax` über alle 4 Köpfe!) aus und setzt `now = "box now" if next_n == 0 else "stay out"`. Wenn `best` und der Rollout-Start voneinander abweichen (etwa durch `action_valid`), widerspricht unsere XAI-Anzeige der DQN-Seite von Benjamin.
- **3 identische Inter-Köpfe bei Regen:** In `env_v2.py` Zeile 15 & 387 gilt: Sobald `rain == 1` (`R["rain"][t] >= 0.5`), montiert **jede** Boxen-Aktion `1, 2 oder 3` physikalisch exakt denselben Reifen `INTERMEDIATE` (`new_name = "INTERMEDIATE"`). Das Q-Netz besitzt aber weiterhin drei separate Ausgabeköpfe $Q_1, Q_2, Q_3$ ohne Action-Masking im Training. Sie als „Pit Inter (Soft/Med/Hard)“ anzuzeigen suggeriert drei verschiedene Reifen; methodisch korrekt müssen sie bei Regen zu einer effektiven Aktion **`Pit Intermediate` mit $Q_{\text{eff}}(\text{Inter}) = \max_{a \in \{1,2,3\} \cap \mathcal{A}_{\text{valid}}} Q(s,a)$** zusammengefasst werden.

### Schwachstelle 3: Stille Zustands-Verfälschung in Benjamins `reset_live()` (`env_v2.py` Zeilen 143–173)
Das ist der gravierendste versteckte Bug für Sensitivitätsanalysen (Modul C) auf Benjamins Code:
- **Ausgenullte Historien-Features:** In `reset_live()` setzt Benjamin hart `team_pace = 0.0`, `self.best_pace_stint = self.last_pace = 0.0` sowie `ahead_pitted = behind_pitted = 0` und `prev_gap_a = gap_a`. Dadurch ist `stint_gap` (Feature-Index 23 in `_obs()`, also der gemessene Zeitverlust im aktuellen Stint!) bei **jedem Live-Aufruf exakt `0.0`** – egal ob der Reifen 2 oder 45 Runden alt ist!
- **Heimliches Überschreiben der Nutzer-Gaps (Gap-Clamping):** In `env_v2.py` Zeilen 156–160 prüft `reset_live()`, ob die vom Nutzer eingegebenen Werte `gap_ahead` und `gap_behind` zwischen die zwei historischen Referenzautos auf Position `P-1` und `P+1` passen. Falls `gap_ahead + gap_behind` größer ist als die historische Lücke `high - low` im Referenzrennen, **überschreibt `reset_live()` stillschweigend `target = 0.5 * (low + high)`**!
  - *Konsequenz für unseren v1-Plan:* Wenn Modul C `gap_ahead` von `0.5 s` bis `10.0 s` variiert, klemmt `reset_live()` den Wert im Hintergrund oft auf z. B. `0.8 s` fest. Ein naiver Kipp-Punkt-Plot würde behaupten: *„Gap Ahead hat keinerlei Einfluss auf Benjamins Q-Werte“*, obwohl in Wahrheit `reset_live()` die Eingabe verworfen hat! Unsere XAI **muss** `info["effective_gap_ahead"]` und `info["effective_gap_behind"]` auslesen, das Clamping transparent machen und zusätzlich Benjamins Pace-Modell (`pace_nn` / `pace_rf`) direkt befragen.

### Schwachstelle 4: Victors stochastischer Rollout, Lap-6-Reward-Hack & ungenutztes `sim_rf.pkl`-Weltmodell
In `RF+RL/f1_env_en.py` (Zeilen 112–168) und `RF+RL/logs_dqn_rf/progress.csv` zeigen sich drei kritische Punkte:
1. **Stochastische SC/VSC-Injektion im Rollout:** Zeile 144 zieht in **jedem** `env.step()` per Zufall `rand_inc = self.np_random.random()` (2 % Safety Car, 1 % VSC). Ein einzelner Rollout `Box now` vs. `Stay out` (Modul D im v1-Plan) vergleicht daher Äpfel mit Birnen, wenn im einen Zweig zufällig in Runde 28 ein Safety Car gewürfelt wird und im anderen nicht! Rollout-Vergleiche für Victor sind nur mit **Common Random Numbers (CRN – identischer Zufalls-Seed-Strom in beiden Zweigen)** und Mittelung über $K$ gepaarte Episoden wissenschaftlich zulässig.
2. **Erklärung des extremen Früh-Stopp-Verhaltens (Reward-Hacking + Untertraining):** Zeile 160–161 vergibt `if prev_compounds_count < 2 and len(self.used_compounds) >= 2 and self.lap > 5: reward += 20.0` (während ein Positionsverlust nur `-2.0` kostet und das Modell laut `progress.csv` nur `49.940` Schritte / `908` Episoden trainiert wurde). Das erklärt kausal, warum Victor ab Runde 6 fast immer sofort `Pit Medium` empfiehlt: Das Q-Netz kassiert lieber sofort die sicheren `+20.0` Punkte für die zweite Reifenmischung als auf ein echtes Boxenfenster zu warten! Eine gute XAI darf dieses Verhalten nicht verschleiern, sondern muss es über das **Weltmodell-Audit** (`sim_rf.pkl`: Was sagt Victors eigener Random-Forest-Simulator für $\Delta \text{Position}$ im nächsten Schritt voraus vs. was tut sein Q-Netz?) sichtbar machen.
3. **Ungenutzte Baum-Varianz in `sim_rf.pkl`:** Victors `sim_rf.pkl` besteht aus echten `RandomForestRegressor`-Ensembles (`pos`, `gap_ahead`, `gap_behind`). Die Streuung über die einzelnen Entscheidungsbäume (`[tree.predict(x) for tree in rf.estimators_]`) liefert ein **exaktes, eingebautes Maß für die Unsicherheit seines Simulators**, das im v1-Plan komplett übersehen wurde!

### Schwachstelle 5: Physikalische Inkonsistenz reiner 1D-Ceteris-Paribus-Sweeps (`Lap` vs. `Tire Age`)
Im v1-Plan (Modul C) sollte jeweils ein Regler isoliert variiert werden (*„Halte `Tire Age = 18` fest und schiebe `Lap` von 1 bis 57“*). Das beantwortet zwar die abstrakte partielle Sensitivität, aber **nicht** die reale Ingenieursfrage an der Boxenmauer: *„Wenn wir jetzt draußen bleiben, in welcher zukünftigen Runde öffnet sich das Boxenfenster?“* Denn auf der Strecke wachsen **`Lap + k` und `Tire Age + k` zwingend synchron um $+1$ pro gefahrener Runde**! Wir brauchen daher zwei klar getrennte Modi:
- **Kinematische Stint-Projektion (`Lap + k, Tire Age + k` gemeinsam):** Wann öffnet sich real das Pit-Window?
- **Kontrafaktische Einzel-Kipp-Punkte (`Tire Age`, `Track Status`, `Position`, `Gap`):** Welcher einzelne Schwellenwert würde die Entscheidung *in genau dieser Runde* kippen?

### Schwachstelle 6: Drei methodische Fallen beim Surrogate-Entscheidungsbaum (Modul E)
1. **In-Sample-Fidelity-Leakage:** Im v1-Plan stand „auf ~1.500 Validation-Zuständen trainieren und Fidelity berichten“. Wer den Surrogate-Baum auf denselben 1.500 Punkten auswertet, auf denen er gefittet wurde, misst Overfitting statt Erklärungstreue! Training der Surrogate-Bäume muss strikt auf **Train-Split-Zuständen** erfolgen, die Fidelity-Messung auf **ungesehenen Validation-/Test-Zuständen** (aus unserem neuen `master_race_splits_70_15_15.csv`).
2. **Mischungs-Informationsverlust bei binärem Baum:** Ein rein binärer Baum (`Stay out` vs. `Box`) verschweigt, *warum* Medium statt Hard oder Soft gewählt wird. Wir brauchen einen **4-Klassen-Surrogate-Baum** (`Stay / Soft / Med / Hard`) plus die aggregierte binäre Boxenstopp-Metrik.
3. **Überkorrektur durch ungefiltertes `class_weight="balanced"`:** Bei einem Verhältnis von 96 : 4 (`Stay` : `Pit`) bläst `class_weight="balanced"` jeden einzelnen Boxenstopp um Faktor 24 auf. Das erzeugt Bäume mit `90 % Pit Recall`, aber miserabler `10–15 % Pit Precision` (der Baum behauptet ständig, das DQN wolle stoppen, obwohl es draußen bleibt). Lösung: Moderates Wurzel-Gewicht $w_c = \sqrt{N / (C \cdot N_c)}$ (oder Tuning von `min_samples_leaf` auf maximalen **Out-of-Sample Macro-F1 / Pit-F1**) und Ausweis der **Majority-Baseline (`~96 %`)** direkt neben der Fidelity.

### Schwachstelle 7: CBR-Whitebox-Lücken (`utils/cbr.py` Zeilen 179–232)
Eine Prüfung von `utils/cbr.py` zeigt drei blinde Flecken im v1-Entwurf:
- **`drop_duplicates(subset=["Year", "GrandPrix", "Driver"], keep="first")`:** Pro historischem Fahrer-Rennen bleibt nur die beste Runde übrig. Wenn die Anfrage bei `Lap = 22 / 57` (`RaceProgress = 0.386`) gestellt wird, der historische Treffer aber bei `Lap = 27 / 70` gematcht wurde, muss XAI explizit die **`Matched Lap` im historischen Rennen** nennen.
- **Fehlende Operationalisierung der historischen Aktion:** Im CBR-Datensatz (`data/f1_pitstop_dataset.csv` / `_training.csv`) ist pro Runde der Zustand gespeichert, nicht automatisch das Label „Empfehlung“. Um aus den Top-$k$-Fällen einen echten **Strategie-Konsens** abzuleiten, müssen wir sauber im historischen Rennen nachschlagen: *Hat dieser Fahrer in `[Matched Lap, Matched Lap + 2]` tatsächlich gestoppt, auf welche Mischung wechselte er, und wie veränderte sich seine Position 5 Runden später ($\Delta \text{Pos}_{+5}$)?*
- **Fehlende Rang-Stabilität (Weight-Sensitivity):** `utils/cbr.py` verdreifacht bei SC/VSC heimlich das Gewicht von `IncidentStatus` (`15 -> 45`). Ein kritischer Prüfer fragt sofort: *„Ist Fall #1 wirklich rundum ähnlich oder nur wegen dieses 3×-Boosts auf Platz 1 gerutscht?“* Ein kleiner **Leave-One-Feature-Out / Ohne-Boost-Rangcheck** beantwortet das exakt.

### Schwachstelle 8: Fehlende Brücke zu unserem eigenen RL-Ansatz (`rl/`-Ordner)
Der v1-Plan behandelte nur Benjamin und Victor. Unser eigener `rl/`-Ansatz (`rl/agent.py`, `rl/env.py`, `rl/simulator.py`, `rl/evaluate_test.py`) besitzt jedoch **drei komplementäre Architekturen** (`Masked Dueling DDQN`, `Maskable PPO`, `Behavioral Cloning`) mit **je 3 trainierten Seeds (`42, 101, 202`)**, einer **harten FIA-/Wetter-Aktionsmaske** und einem **kalibrierten physikalischen Rundenzeit-/Boxenverlust-Simulator**. Der Bauplan muss zeigen, wie alle vier Systeme (**Benjamin**, **Victor**, **CBR**, **unser `rl/`**) unter **einem einheitlichen XAI-Rahmen und einer kompatiblen Confidence-Skala `[0–100 %]`** zusammengeführt werden.

---

## 8. Mathematisch fundierter, kalibrierter Confidence Score (v2-Lösung)

Als Professor fordere ich von einem Confidence Score $C(s) \in [0, 100\,\%]$ vier strikte Axiome:
1. **Skaleninvarianz:** Unabhängig davon, ob ein Modell Rewards um `0` (Benjamin) oder `+75` (Victor) nutzt.
2. **Hierarchische Trennschärfe (Kein Compound-Tie-Kollaps):** Ein Gleichstand zwischen `Pit Medium` und `Pit Hard` bei klarem Rückstand von `Stay out` muss **hohe Boxenstopp-Sicherheit** und **niedrige Mischungs-Sicherheit** melden – niemals pauschal „0 % sicher“.
3. **Rausch-Festigkeit (Keine Flat-Noise-Inflation):** Winzige Q-Differenzen nahe `0` müssen nahe `0 %` landen.
4. **Epistemische & OOD-Ehrlichkeit:** Wenn mehrere Trainings-Seeds sich widersprechen oder der Zustand außerhalb des gültigen Modellbereichs liegt (z. B. Regen bei Trocken-Modellen oder harter FIA-Regelzwang), muss die Vertrauenswürdigkeit sichtbar sinken bzw. als **`Rule Override` / `Out-of-Domain`** gekennzeichnet werden.

### 8.1 Zweistufige hierarchische Zerlegung für Q-Learning-Modelle (Benjamin & Victor)
Sei $\mathcal{A}_{\text{valid}}(s) \subseteq \{0, 1, 2, 3\}$ die Menge der in Zustand $s$ physikalisch/regulatorisch zulässigen Aktionen (wobei bei Benjamin unter `rain == 1` die Boxenaktionen $\{1,2,3\}$ zu einer einzigen effektiven Aktion `Pit Intermediate` mit $Q_{\text{pit}}^*(s) = \max_{a \in \{1,2,3\}\cap\mathcal{A}_{\text{valid}}} Q(s,a)$ kollabiert werden).

Wir definieren den **signierten Boxenstopp-Vorteil (Pit Advantage)**:
$$\Delta Q_{\text{pit}}(s) = \max_{a \in \mathcal{A}_{\text{valid}}(s) \setminus \{0\}} Q(s, a) - Q(s, 0)$$
- $\Delta Q_{\text{pit}}(s) > 0 \implies$ Modell bevorzugt **Boxenstopp**; $\Delta Q_{\text{pit}}(s) < 0 \implies$ Modell bevorzugt **Draußenbleiben (`Stay out`)**.

#### Stufe 1: Empirische Perzentil-Sicherheit der Hauptentscheidung (`Pit` vs. `Stay`) — $C_{\text{act}}(s)$
Für jedes Modell $m$ werten wir einmalig offline auf $M \approx 2.000$ repräsentativen Rennzuständen $\{s_k\}_{k=1}^M$ des Validation-Splits die Verteilung der absoluten Entscheidungsabstände $\{|\Delta Q_{\text{pit}}^{(m)}(s_k)|\}_{k=1}^M$ aus und speichern 101 Quantil-Stützstellen $q_{0.00}^{(m)}, q_{0.01}^{(m)}, \dots, q_{1.00}^{(m)}$.
Die **skalenfreie Aktions-Sicherheit** ist der empirische Verteilungsrang (ECDF-Perzentil):
$$C_{\text{act}}^{(m)}(s) = 100 \cdot \hat{F}_{|\Delta Q_{\text{pit}}^{(m)}|}\!\Big(\big|\Delta Q_{\text{pit}}^{(m)}(s)\big|\Big) \in [0, 100\,\%]$$
- **Interpretation für jeden Nutzer sofort klar:** *„$C_{\text{act}} = 84\,\%$ bedeutet: Der Q-Vorsprung zwischen Boxenstopp und Draußenbleiben ist in dieser Situation größer als in 84 % aller echten Rennsituationen dieses Modells.“*

#### Stufe 2: Mischungs-Sicherheit unter den Boxen-Optionen — $C_{\text{comp}}(s)$
Seien $Q_{\text{pit},(1)}(s) \ge Q_{\text{pit},(2)}(s)$ die beiden besten zulässigen Boxen-Mischungen (falls mindestens zwei verschiedene Mischungen zulässig sind; bei nur einer zulässigen Mischung wie `Pit Intermediate` im Regen oder letzter Pflicht-Mischung ist $C_{\text{comp}}(s) = 100\,\%$ mit Zusatz `[einzige legale Option]`). Dann ist analog:
$$C_{\text{comp}}^{(m)}(s) = 100 \cdot \hat{F}_{\Delta Q_{\text{comp}}^{(m)}}\!\Big(Q_{\text{pit},(1)}^{(m)}(s) - Q_{\text{pit},(2)}^{(m)}(s)\Big)$$

### 8.2 Epistemischer Konsens-Faktor & Domain-Validity-Gate ($C_{\text{total}}$)
Die ECDF misst, wie entschlossen **ein** Checkpoint ist (*aleatorische / Margin-Sicherheit*). Um echte **Modell-Verlässlichkeit (*epistemische Sicherheit*)** einzubauen, nutzen wir Artefakte, die bereits fertig trainiert im Repository liegen:

1. **Benjamin (`dqn_sim/experiments/runs/`):**
   Im Ordner `dqn_sim/experiments/runs/` liegen bereits **4 unabhängig trainierte Seeds für Benjamins NN-DQN** (`dqn_nn_rj_s0_s0`, `s1_s1`, `s2_s2`, `s3_s3`) und **2 Seeds für Benjamins RF-DQN** (`dqn_rf_rj_s0_s0`, `s1_s1`)!
   Sei $A_{\text{seed}}(s) = \frac{1}{S} \sum_{j=1}^S \mathbb{I}\!\left[a_j^*(s) = a_{\text{main}}^*(s)\right] \in \left[\frac{1}{4}, 1\right]$ die **Seed-Übereinstimmungsrate** (bzw. binär auf `Pit` vs. `Stay`: $A_{\text{seed}}^{\text{pit}}(s)$).
   - Stimmen alle 4 NN-Seeds überein (`4/4 Seeds agree`), ist $A_{\text{seed}} = 1.00$. Spalten sich die Seeds `2/4` vs. `2/4`, deckt das sofort epistemische Instabilität auf!

2. **Victor (`RF+RL/sim_rf.pkl`):**
   Victor hat nur einen DQN-Checkpoint (`dqn_f1_rf.zip`), aber sein gelerntes Weltmodell `sim_rf.pkl` enthält die Einzelbäume `rf_pos.estimators_`. Wir berechnen für den empfohlenen Übergang $(s, a^*)$ die **Inter-Tree-Standardabweichung** $\sigma_{\text{RF}}(s, a^*) = \text{Std}_{b=1..B}\big(\hat{y}_b^{\text{pos}}(s, a^*)\big)$ und normieren sie über ihre empirische Validation-ECDF zu einer **Weltmodell-Stabilität** $S_{\text{world}}(s) = 1 - \hat{F}_{\sigma_{\text{RF}}}\big(\sigma_{\text{RF}}(s, a^*)\big) \in [0, 1]$.

3. **Domain-Validity-Gate $g_{\text{OOD}}(s) \in \{0, 0.5, 1\}$:**
   - $g_{\text{OOD}}(s) = 0$ (**`[OUT OF DOMAIN]`**): Victor bei `Weather = Rain` oder `Current tire ∈ {Inter, Wet}` (sein Simulator kennt ausschließlich `SOFT/MEDIUM/HARD`!).
   - $g_{\text{OOD}}(s) = 0.5$ (**`[CLAMPED / PARTIAL STATE]`**): Benjamin, wenn `reset_live()` die eingegebenen Gaps um mehr als `1.5 s` hart beschneiden musste (`|gap_input - effective_gap| > 1.5 s`) oder wenn `Weather = Rain` auf einer historischen Trocken-Referenzstrecke erzwungen wird (`R["rain"][t] == 0` im Referenzrennen, wodurch Benjamin trotz UI-Auswahl „Rain“ intern Trocken-Physik rechnet!).
   - **Sonderfall `[RULE OVERRIDE]`:** Greift ein harter Umgebungszwang (z. B. `Lap == max_laps`, `Tire age < 2` oder `vorletzte Runde ohne 2. Trockenmischung`), wird **keine künstliche Netz-Confidence** angezeigt, sondern **`100 % [Mandatory Rule Override]`** plus darunter transparent die rohe Netz-Präferenz.

Damit lautet der **kalibrierte Gesamt-Confidence-Score** für Benjamin & Victor:
$$C_{\text{total}}(s) = g_{\text{OOD}}(s) \cdot \Big(0.65 \cdot C_{\text{act}}(s) + 0.35 \cdot 100 \cdot E_{\text{epistemic}}(s)\Big)$$
mit $E_{\text{epistemic}}(s) = A_{\text{seed}}^{\text{pit}}(s)$ für Benjamin und $E_{\text{epistemic}}(s) = S_{\text{world}}(s)$ für Victor, wobei in der UI **sowohl der Gesamtscore $C_{\text{total}}$ als auch seine zwei Unterzeilen (`Pit-vs-Stay Percentile`, `Compound Percentile`, `Seed/World Stability`)** offen ausgewiesen werden.

### 8.3 Härtetest der neuen Formel an den 3 Fehlerfällen
| Szenario | Naive Formel `(Q1-Q2)/(Q1-Q4)` | Neuer 2-Stufen + Ensemble Score | Urteil |
| :--- | :--- | :--- | :--- |
| **1. Compound-Tie:** `Med=+4.00, Hard=+3.96, Stay=-3.00`, `4/4` Seeds wollen stoppen | `0.6 %` *(komplett falsch!)* | **$C_{\text{act}} = 97\,\%$ (Pit!)**, $C_{\text{comp}} = 6\,\%$ *(Med ≈ Hard)*, Seeds `4/4` $\implies$ **$C_{\text{total}} = 98\,\%$ für Boxenstopp** (mit Hinweis *„Mischung Med/Hard gleichwertig“*) | **Bestanden** |
| **2. Flat Noise:** `Q = [-1.000, -1.008, -1.010, -1.010]`, Seeds `2/4` gespalten | `80.0 %` *(Scheinsicherheit!)* | $|\Delta Q_{\text{pit}}| = 0.008 \implies$ **$C_{\text{act}} = 4\,\%$**, Seeds `2/4` (`50 %`) $\implies$ **$C_{\text{total}} = 20\,\%$ (Niedrig / Unentschieden)** | **Bestanden** |
| **3. Regen-Anfrage bei Victor (`Rain`):** `Q` liefert großen Abstand auf Trocken-Features | `99.8 %` *(gefährlicher OOD-Fehler!)* | $g_{\text{OOD}} = 0 \implies$ **$C_{\text{total}} = 0\,\%$ `[OUT OF DOMAIN: Dry-only Model]`** | **Bestanden** |

### 8.4 Kompatible Confidence Scores für CBR und unseren eigenen `rl/`-Ansatz
Damit alle vier Ansätze auf der Übersichtsseite eine methodisch ehrliche `[0–100 %]`-Confidence tragen:
- **CBR Confidence $C_{\text{CBR}}(q)$:**
  Seien $s_1, \dots, s_k \in [0, 1]$ die Ähnlichkeiten der Top-$k$ historischen Treffer und $y_j \in \{0, 1\}$ deren tatsächliche Boxenstopp-Entscheidung im Fenster `[Matched Lap, Matched Lap + 2]`. Mit dem ähnlichkeitsgewichteten Mehrheitsanteil $A_k = \frac{\max(\sum_{j: y_j=1} s_j, \sum_{j: y_j=0} s_j)}{\sum_{j=1}^k s_j} \in [0.5, 1.0]$ und der effektiven Nachbarschaftsabdeckung $D_k = \frac{1}{k}\sum_{j=1}^k s_j$ definieren wir:
  $$C_{\text{CBR}}(q) = 100 \cdot D_k \cdot (2 A_k - 1) \in [0, 100\,\%]$$
  *(Hohe Confidence nur dann, wenn die gefundenen historischen Rennen **sowohl wirklich ähnlich sind** ($D_k$ hoch) **als auch dieselbe Strategie fuhren** ($A_k \to 1$)! Wenn Top-5 zu 90 % ähnlich sind, aber 3 draußen blieben und 2 stoppten, fällt $2 A_k - 1 = 0.20 \implies C_{\text{CBR}} = 18\,\%$ – absolut ehrlich!)*
- **Unser `rl/`-Ansatz Confidence $C_{\text{RL}}(s)$:**
  Für **`Maskable PPO`** liefert die maskierte Softmax-Policy $\pi_\theta(a \mid s)$ direkt echte Aktionswahrscheinlichkeiten $\pi_{\text{pit}}(s) = \sum_{a \in \{1,2,3,4\} \cap \mathcal{A}_{\text{valid}}} \pi_\theta(a \mid s)$ sowie die normierte Gewissheit $1 - \frac{H(\pi_\theta(\cdot|s))}{\ln |\mathcal{A}_{\text{valid}}(s)|}$; für **`Masked Dueling DDQN`** nutzen wir exakt dieselbe Advantage-ECDF $\hat{F}_{|\Delta A_{\text{pit}}|}$ wie oben. Kombiniert mit der **3-Seed-Übereinstimmung (`s42, s101, s202`)** und dem **Architektur-Konsens (`PPO` vs. `DDQN`)** ergibt sich:
  $$C_{\text{RL}}(s) = 0.65 \cdot C_{\text{act, RL}}(s) + 0.35 \cdot 100 \cdot A_{3\text{-seeds}}(s)$$

---

## 9. Iteratives Professor-Review der Verbesserungen (Runden 3 bis 5 bis 0 Kritikpunkte)

### Review-Runde 3: Prüfung auf Latenz, Determinismus & kognitive Belastung im UI
Als kritischer Professor prüfe ich nun unseren verbesserten v2-Entwurf auf neue Folgeprobleme:

1. **Kritikpunkt E (Laufzeit-Budget im interaktiven Live-Cockpit):**
   *„Sie wollen jetzt 4 NN-Seeds + 2 RF-Seeds bei Benjamin laden, 2.000 Validation-Zustände für ECDF-Perzentile auswerten, 20 gepaarte CRN-Rollouts bei Victor rechnen und vier Tiefe-3/4-Surrogate-Bäume fitten. Dauert ein Klick auf `+1 Lap` dann 8 Sekunden?“*
   - **Lösung im Bauplan:** Strikte Trennung in **Offline-/Start-Kalibrierung** und **Live-Inferenz (`< 80 ms`)**:
     - Die ECDF-Quantiltabellen (101 Floats pro Modell) und die Out-of-Sample-Surrogate-Bäume hängen **nicht** vom aktuellen Klick ab – sie werden einmalig vorberechnet (bzw. beim ersten App-Start per `@st.cache_resource` in eine kleine JSON/PKL-Cache-Datei geschrieben). Live kostet ein ECDF-Lookup `np.searchsorted` unter **0,05 ms**!
     - Die Zusatz-Seeds (`s0..s3` bei Benjamin, `s42/101/202` bei `rl/`) sind winzige MLPs (`64×64` bzw. `128×128`, jeweils `< 150 KB`). Ein Forward-Pass eines einzelnen Zustands durch alle 6 Checkpoints dauert in PyTorch auf CPU zusammen **< 3 ms**!
     - CRN-Rollouts bis Rennende (`~40` Runden) werden **erst berechnet, wenn der Nutzer den Tab „Trajectory & Rollout“ öffnet** (oder mit kompaktem $K=7$ CRN-Seeds in `~45 ms`).

2. **Kritikpunkt F (Benjamins Regen-Falle im historischen Referenzrennen):**
   *„Sie haben in Schwachstelle 3 entdeckt, dass `env_v2.py` das Regen-Flag `R['rain'][t]` aus dem geladenen historischen Referenzrennen liest (`env_v2.py` Zeile 184 & 387), NICHT aus einem freien UI-Parameter! Wenn der Nutzer `Bahrain 2024` (trocken) ausgewählt hat und im Cockpit auf `Rain` klickt – was passiert dann in Benjamins Code?“*
   - **Exzellenter Fund – Korrektur im Bauplan:** In `dqn_sim/advisor.py` übergibt `recommend()` überhaupt keinen `weather`-Parameter an `env.reset_live()`! Das heißt: In unserem bisherigen `utils/xai.py` wurde bei `Rain` lediglich „Pit Inter“ ans Label geschrieben, während Benjamins `env_v2` für Bahrain im Hintergrund `R["rain"][t] = 0.0` (knochentrocken!) ins Netz eingespeist hat!
   - **Saubere Lösung ohne Veränderung von Benjamins Dateien:**
     1. Im **Standard-Modus („Exact Teammate Behavior“)** speisen wir exakt den unmodifizierten `reset_live()`-Zustand ein und blenden bei `UI Weather == Rain`, aber `env.R["rain"][t] == 0` ein unübersehbares gelbes Diagnose-Banner ein: **`[Env Limitation: Reference race is dry — Benjamin's advisor ignores live Rain unless race data has rain=1]`**.
     2. Optional für den Counterfactual-Check können wir auf einer **flüchtigen In-Memory-Kopie** des Referenz-Dicts `R_copy["rain"][:] = 1.0` setzen (ohne jede Dateiänderung an `dqn_sim/`!), um zu zeigen, was Benjamins Q-Netz bei echtem `rain=1`-Feature im Beobachtungsvektor (`obs[19] = 1.0`) tun würde! Das ist erstklassige wissenschaftliche Modell-Forensik.

3. **Kritikpunkt G (UI-Überladung – Gefahr eines erschlagenden Zahlenfriedhofs):**
   *„Wenn Sie pro Modell Q-Werte, 2 Confidence-Stufen, Seed-Konsens, Weltmodell-Vorhersage, Clamping-Warnung, Kipp-Punkte, Rollout und Surrogate-Baum gleichzeitig untereinander rendern, scrollt der Nutzer 5 Bildschirmseiten!“*
   - **Lösung im Bauplan (3-Ebenen Progressive Disclosure):**
     - **Ebene 1 (Immer sichtbar direkt unter dem 3-Zeilen-Cockpit):** Kompakte **Vergleichs-Karten nebeneinander** (Empfehlung + 1-Satz-Begründung in Klartext + kalibrierter Confidence-Balken + 1-Zeilen-Warnbadge falls `Rule Override`, `Gap Clamped` oder `Out-of-Domain`).
     - **Ebene 2 (4 aufgeräumte XAI-Tabs darunter):**
       - Tab 1: *Local Why & Confidence* (Q-/Advantage-Balken, Weltmodell-Check `pace`/`sim_rf`, CBR-Beiträge)
       - Tab 2: *When to Pit & Tipping Points* (Kinematische Stint-Projektion `Lap+k & Age+k` + 1D-Kipp-Punkte + kompakte `Tire Age × Track Status`-Matrix)
       - Tab 3: *What-If Trajectory Rollout* (CRN-gepaarter Verlauf `Box now` vs. `Stay out` bis Zielflagge)
       - Tab 4: *Global Strategy Rules & Model Audit* (Out-of-Sample Tiefe-3/4-Surrogate-Bäume + ehrliche Stärken/Schwächen-Diagnosetabelle aller Ansätze).

### Review-Runde 4: Prüfung der Sonderfälle & Cross-Model-Fairness
1. **Kritikpunkt H (Fairness des ECDF-Confidence-Scores bei global verzerrten Modellen):**
   *„Victors Modell will wegen des `+20`-Bonus ab Runde 6 fast immer stoppen. Wenn sein $\Delta Q_{\text{pit}}$ in Runde 15 auf dem 85. Perzentil seiner eigenen Verteilung liegt, zeigt Ihre Karte `85 % Model Confidence` für einen strategisch unsinnigen Stopp in Runde 15. Verwirrt das den Nutzer?“*
   - **Präzisierung im Bauplan:** Wir trennen begrifflich sauber **Internal Decision Certainty** (*„Wie entschlossen ist dieses Modell intern?“*) von **Global Policy Sanity / Audit Flags**:
     - Der Balken heißt präzise **`Model Certainty`** (misst ehrlich, wie sicher sich *Victor* seiner eigenen Empfehlung ist).
     - Direkt daneben prüft der **World-Model Reality Check** Victors eigenes `sim_rf.pkl`: Wenn Victors Q-Netz `Pit Medium` mit hoher Sicherheit fordert, sein eigener RF-Simulator für diesen Stopp aber **+5 verlorene Positionen ohne Pace-Gewinn** vorhersagt, erscheint sofort der gelbe Erklär-Hinweis: **`[Reward-Bonus Driven: Q-net seeks +20 compound bonus despite RF predicting position loss]`**. Damit versteht jeder Betrachter *sowohl* die Sicherheit des Netzes *als auch* den Grund für seine Fehlkalibrierung!

2. **Kritikpunkt I (Einzige legale Mischung & Pflichtstopp in vorletzter Runde):**
   - Wenn $|\mathcal{A}_{\text{valid}}(s) \setminus \{0\}| = 1$ (z. B. Regen → nur `Intermediate`, oder vorletzte Runde ohne zweite Trockenmischung), wird $C_{\text{comp}}$ als `N/A (single legal compound)` dargestellt statt durch `0` zu teilen.
   - Wenn $\mathcal{A}_{\text{valid}}(s) = \{0\}$ (`Stay out` erzwungen in letzter Runde oder bei `Tire age < 2`), wird `Mandatory Stay Out (Env Rule)` angezeigt.

### Review-Runde 5: Endgültige Professor-Abnahme (0 verbleibende Kritikpunkte)
| Prüfkriterium | Status | Begründung |
| :--- | :---: | :--- |
| **1. Code-Treue (Faithfulness)** | **Bestanden** | Berücksichtigt `reset_live()`-Clamping, `stint_gap=0`, Regen-Inter-Kollaps, `advisor`-Rollout, Victors `3 %` Zufalls-SC & `+20`-Bonus sowie CBR-`3×`-Boost exakt wie implementiert. |
| **2. Mathematische Korrektheit der Confidence** | **Bestanden** | 2-Stufen-ECDF + Multi-Seed-/RF-Tree-Konsens + OOD-Gate löst Compound-Tie, Flat-Noise und OOD-Überkonfidenz ohne freie Willkür-Konstanten im Nenner. |
| **3. Physikalische Plausibilität (Formel 1)** | **Bestanden** | Trennt kinematische Stint-Projektion (`Lap+k & Age+k`) sauber von kontrafaktischen Einzel-Kipp-Punkten; CRN verhindert Zufalls-SC-Verzerrung im Rollout. |
| **4. Statistische Ehrlichkeit (Kein Leakage)** | **Bestanden** | Surrogate-Bäume und ECDF strikt getrennt auf Train vs. Held-Out (`master_race_splits_70_15_15.csv`) mit `Majority Baseline`, `Balanced Fidelity`, `Pit Precision` & `Pit Recall`. |
| **5. Vollständigkeit über alle 4 Projektteile** | **Bestanden** | Einheitlicher XAI-Rahmen für **Benjamin (`dqn_sim`)**, **Victor (`RF+RL`)**, **CBR (`utils/cbr.py`)** und **unseren `rl/`-Ansatz**. |
| **6. Nicht-Invasivität & Minimaler Code** | **Bestanden** | **0 Zeilen Änderung** an Fremdcode; klare, lineare Hilfsfunktionen mit `< 100 ms` Live-Latenz. |

> **Finales Professor-Urteil nach Runde 5:** **0 offene methodische oder praktische Kritikpunkte. Freigabe als verbindlicher Architektur-Bauplan.**

---

## 10. Verbindlicher XAI-Bauplan („Blueprint“ — ohne Code-Umsetzung)

### 10.1 Systemarchitektur & Datenfluss (Alle 4 Strategie-Systeme)

```mermaid
flowchart TD
    UI["Live Race Cockpit (explainability_overview.py)<br/>Track, Lap, Position, Gaps, Tire & Age, Status, Weather, Temp, Used Compounds"]
    CAL["Cached XAI Calibration (einmalig beim Start geladen)<br/>ECDF-Quantile | Out-of-Sample Surrogate-Bäume | Multi-Seed-Handles"]

    UI --> BEN["Benjamin Adapter (read-only dqn_sim/)<br/>dqn_nn + 4 Seeds | dqn_rf + 2 Seeds<br/>pace_nn / pace_rf + Effective-Gap-Inspector"]
    UI --> VIC["Victor Adapter (read-only RF+RL/)<br/>dqn_f1_rf + sim_rf.pkl (Tree-Ensemble)<br/>OOD-Guard (Dry-only) + CRN-Rollout"]
    UI --> CBR["CBR Whitebox Adapter (read-only utils/cbr.py)<br/>Exakte %-Beiträge c_i & Abzüge d_i<br/>3x-Boost-Check + Top-k [t, t+2] Strategie-Konsens"]
    UI --> ORL["Our RL Adapter (read-only rl/)<br/>Maskable PPO + Masked Dueling DDQN + Historical BC<br/>3 Seeds (42/101/202) + Sekunden-Zerlegung"]

    CAL --> L1["Layer 1: Verdict, Calibrated Confidence & World-Model Check"]
    BEN --> L1
    VIC --> L1
    CBR --> L1
    ORL --> L1

    L1 --> T1["Tab 1: Local Why & Confidence<br/>Q/Advantage/Probabilities, Simulator-Peek, CBR Feature-Breakdown"]
    L1 --> T2["Tab 2: Pit-Window Forecast & Tipping Points<br/>Kinematisch (Lap+k, Age+k) | 1D-Schwellen | 2D (Tire Age x Track Status)"]
    L1 --> T3["Tab 3: Counterfactual Trajectory (CRN)<br/>Box Now vs. Stay Out bis Rennende + Cross-Simulator-Check"]
    L1 --> T4["Tab 4: Global Surrogate Rules & Model Audit<br/>Out-of-Sample Tiefe-3/4 IF-THEN-Bäume + Stärken/Schwächen-Matrix"]
```

---

### 10.2 Bauplan Teil A: Benjamin (`dqn_sim/`) & Victor (`RF+RL/`)

#### Modul A0 — Einmalige Kalibrierung & Multi-Seed-Registry (Offline / `@st.cache_resource`)
- **Zustandsstichprobe:** Zieht $M = 2.000$ reale Rennzustände aus den 19 Validation-Rennen unseres gemeinsamen Splits (`rl/data/master_race_splits_70_15_15.csv`, `split == "val"`), sodass alle Modelle auf **exakt denselben historischen Rennsituationen** kalibriert werden.
- **Gespeicherte Kalibrierungs-Artefakte (kompaktes Dict im Speicher / JSON-Cache):**
  1. `ecdf_pit_margin[model_id]`: 101 Quantile von $|\Delta Q_{\text{pit}}(s)|$ für `benjamin_nn`, `benjamin_rf`, `victor_rf_dqn`.
  2. `ecdf_comp_margin[model_id]`: 101 Quantile von $Q_{\text{pit},(1)}(s) - Q_{\text{pit},(2)}(s)$.
  3. `victor_rf_std_ecdf`: 101 Quantile der Baum-Standardabweichung $\sigma_{\text{RF}}(s, a)$ über `sim_rf["pos"].estimators_`.
  4. **Seed-Ensemble-Loader für Benjamin:** Lädt read-only die vorhandenen Multi-Seed-Checkpoints aus `dqn_sim/experiments/runs/dqn_nn_rj_s{0..3}_s{0..3}/best_model.zip` (4 Seeds) und `dqn_rf_rj_s{0..1}_s{0..1}/best_model.zip` (2 Seeds).

#### Modul A1 — Lokaler Entscheidungs-, Override-, Confidence- & Weltmodell-Inspektor
Für den aktuell im Cockpit eingestellten Rennzustand liefert `explain_teammate_local(...)` vier präzise Bausteine:
1. **Regel- & Umgebungs-Wächter (vor dem Q-Netz):**
   - Prüft bei **Benjamin**:
     - `env.action_valid(a)` für `a ∈ {0,1,2,3}` (erkennt `Lap == N`, `Tire age < 2`, obligatorischen `Rule-D`-Stopp in der vorletzten Runde).
     - **Regen-Konsistenz:** Vergleicht UI-Wetter mit `env.R["rain"][t]`. Falls `rain == 1`, werden Aktionen `1, 2, 3` sauber zu **`Pit Intermediate` ($\max Q_{1..3}$)** gebündelt; falls `UI == Rain` auf trockenem Referenzrennen, wird das Diagnose-Flag `dry_reference_mismatch = True` gesetzt (plus optionaler In-Memory-`rain=1`-Gegentest).
     - **Gap-Clamping-Detektor:** Liest `info["effective_gap_ahead"]` und `info["effective_gap_behind"]` aus `reset_live()` aus und meldet jede stille Beschneidung $> 0.5\,\text{s}$ explizit (`"Input 4.0 s -> clamped by ref race to 0.9 s"`).
     - **Rollout-Konsistenzcheck:** Prüft, ob `argmax_{valid} Q` mit `advisor._rollout_from(...)` (`next_n == 0`) übereinstimmt; falls nicht, werden beide transparent erklärt.
   - Prüft bei **Victor**:
     - `OOD-Gate`: Markiert `Weather == Rain` oder `Current tire ∈ {Inter, Wet}` sofort als `Out-of-Domain (Dry-only model)` mit $C_{\text{total}} = 0\,\%$.
2. **Q-Wert-Ranking & Pit Advantage $\Delta Q_{\text{pit}}$:**
   - Sortierte Balken aller legalen Aktionen (in der jeweiligen Modelleinheit) + hervorgehobener Boxenstopp-Vorteil $\Delta Q_{\text{pit}}$ und ein automatisch generierter **1-Satz-Klartext** (z. B. *„Stay out führt deutlich vor Pit Medium ($\Delta Q_{\text{pit}} = -2.12$, 81. Perzentil); 4/4 Trainings-Seeds stimmen überein.“*).
3. **Kalibrierter Confidence Score ($C_{\text{total}}, C_{\text{act}}, C_{\text{comp}}, \text{Epistemic Stability}$):**
   - Exakt nach Formel aus Abschnitt 8.2 berechnet.
4. **Direkter Blick ins gelernte Weltmodell („World-Model Reality Check“):**
   - **Benjamin:** Fragt `pace_nn` bzw. `pace_rf` direkt für den aktuellen Zustand ab:
     - Geschätzte aktuelle Rundenzeit-Delta vs. frischer `Soft / Medium / Hard` ($\Delta t_{\text{fresh gain}}$ in `s/lap`),
     - Aktueller Boxenverlust `_pit_loss(inc)` in Sekunden (z. B. `21.5 s` unter Grün vs. `~13.3 s` unter SC / `~16.1 s` unter VSC),
     - Erwartete Rejoin-Position nach `_rejoin(inc)`.
     - *Aha-Effekt für den Nutzer:* Man sieht sofort in echten Sekunden: *„Frischer Medium wäre aktuell 0,95 s/Runde schneller, kostet aber 21,5 s in der Box (~23 Runden Amortisation) und wirft dich von P5 auf P11 zurück.“*
   - **Victor:** Fragt `sim_rf.pkl` (`pos`, `gap_ahead`, `gap_behind`) direkt für `action = Stay out` vs. `action = Best Pit` ab:
     - Erwartete Position nächste Runde ohne Stopp vs. mit Stopp ($\widehat{\text{Pos}}_{\text{stay}}$ vs. $\widehat{\text{Pos}}_{\text{pit}}$) inklusive Baum-Streuung $\pm \sigma_{\text{RF}}$,
     - Prüft, ob `lap > 5` und `len(used_compounds) == 1` aktiv ist → deckt den **`+20`-Regel-D-Reward-Bonus** als Ursache früher Boxenstopps kausal auf!

#### Modul A2 — Kinematische Stint-Projektion, 1D-Kipp-Punkte & 2D-Strategie-Matrix
1. **Kinematische Stint-Projektion („When does the pit window open?“):**
   - Simuliert das Draußenbleiben über die nächsten $k = 0, 1, \dots, 20$ Runden durch gleichzeitiges Fortschreiben von **`Lap + k` und `Tire Age + k`** (bei konstantem Wetter/Status) und plottet $\Delta Q_{\text{pit}}(t + k)$ für Benjamin NN, Benjamin RF und Victor in einem gemeinsamen Nulllinien-Diagramm (normiert auf ECDF-Perzentile `[-100 %, +100 %]`, wobei `> 0` = Boxenfenster offen!).
   - Markiert exakt die **Öffnungs-Runde $L^* = t + k^*$**, ab der jedes Modell zum Stopp wechselt.
2. **Kontrafaktische 1D-Kipp-Punkte (in der aktuellen Runde $t$):**
   - Kompakte Tabelle der minimalen Änderung einzelner Größen, die die aktuelle Empfehlung sofort umdreht:
     - `Tire Age` ($1 \dots 45$),
     - `Track Status` (`Green` $\leftrightarrow$ `VSC` $\leftrightarrow$ `Safety Car`),
     - `Position` ($P1 \dots P20$),
     - `Gap Behind / Ahead` *(bei Benjamin unter Ausweis des unbeschnittenen Bereichs `[low, high]` aus `reset_live()`!)*.
3. **2D-Strategie-Regimekarte (`Tire Age × Track Status`):**
   - Kompakte `3 × 10`-Heatmap (`Green / VSC / SC` $\times$ `Tire Age 5..50`) nebeneinander für Benjamin NN, Benjamin RF und Victor: Zeigt auf einen Blick, ob ein Modell den „billigen“ Safety-Car-Stopp verstanden hat (Kipp-Grenze verschiebt sich unter SC um ~10–15 Runden nach links) oder starr bleibt.

#### Modul A3 — CRN-gepaarter Counterfactual Trajectory Rollout (`Box Now` vs. `Stay Out`)
- Vergleicht ab dem aktuellen Zustand zwei erzwungene Start-Entscheidungen in Runde $t$:
  - **Zweig A (`Stay out now`):** Erzwingt in Runde $t$ Aktion `0`, danach übernimmt die jeweilige Policy bis Rennende.
  - **Zweig B (`Box now`):** Erzwingt in Runde $t$ den besten legalen Boxenstopp $a_{\text{pit}}^*$, danach übernimmt dieselbe Policy bis Rennende.
- **Methodische Absicherung:**
  - Für **Benjamin** deterministisch im eigenen Simulator + **Cross-Simulator-Gegenprobe** (Benjamins NN-Entscheidung im RF-Simulator ausgewertet und umgekehrt: bleibt der Gewinn bestehen oder war er Simulator-Overfitting?).
  - Für **Victor** mit **Common Random Numbers (CRN)** über $K = 9$ feste Zufalls-Seeds (`seed = 100..108`), sodass zufällige 3-%-SC/VSC-Ereignisse in beiden Zweigen in exakt denselben Runden auftreten! Berichtet Mittelwert $\pm$ Spannweite der Endposition (`E[Final Pos | Box now] - E[Final Pos | Stay out]`) und Gesamtstopps.

#### Modul A4 — Globale Whitebox-Regeln: Out-of-Sample 4-Klassen-Surrogate-Baum & Policy-Audit
- **Strikte Datentrennung (Kein Leakage):**
  - Training der Surrogate-Bäume auf $N_{\text{train}} \approx 3.000$ Zuständen aus dem `train`-Split (`master_race_splits_70_15_15.csv`).
  - Evaluation auf $N_{\text{eval}} \approx 1.500$ ungesehenen Zuständen aus dem `val`/`test`-Split.
- **Gemeinsamer, menschlich lesbarer 10-Feature-Raum:**
  `Lap`, `RaceProgress`, `Position`, `Compound`, `TireAge`, `StopsDone`, `HasTwoCompounds`, `GapAhead`, `GapBehind`, `TrackStatus (Green/VSC/SC)`.
- **Modellierung:** Entscheidungsbaum der Tiefe `3` (optional umschaltbar auf `4`) mit moderater Wurzel-Klassengewichtung $w_c = \sqrt{N / (C \cdot N_c)}$, sodass weder die `96 % Stay-out`-Mehrheit alles erschlägt noch die `Pit Precision` kollabiert.
- **Pflicht-Metriken über jedem Regelbaum:**
  `Out-of-Sample Fidelity (%)` vs. `Majority Baseline (%)`, `Balanced Accuracy (%)`, `Pit Precision (%)`, `Pit Recall (%)` und `Pit F1 (%)` – ergänzt um eine ehrliche **Modell-Diagnosebox** (z. B. Victors Lap-6-Rule-D-Trigger, Benjamins konservativer `0.015 s/lap`-Stopp-Malus).

---

### 10.3 Bauplan Teil B: Case-Based Reasoning (`utils/cbr.py` & `utils/cbr_settings.py`)

CBR ist von Natur aus ein **fallbasiertes Whitebox-System** – man darf es niemals mit Black-Box-Approximationen zukleistern, sondern muss seine eigene Ähnlichkeits- und Fall-Logik gläsern machen:

1. **Exakte additive Ähnlichkeits- & Abzugs-Zerlegung (für Top-Fall #1 bis #5):**
   Mit den effektiven Gewichten $\tilde{w}_i(q)$ aus `utils/cbr.py` (inklusive `GapToCarAhead = 0` auf `P1` und dem `3×`-Gewichtsboost auf `IncidentStatus` bei SC/VSC) und $\tilde{W}(q) = \sum_i \tilde{w}_i(q)$ gilt exakt ohne Restfehler:
   $$\text{Similarity}(q, x) = \sum_{i=1}^{13} \underbrace{\frac{\tilde{w}_i(q) \cdot s_i(q_i, x_i)}{\tilde{W}(q)}}_{\text{Positiver Beitrag } c_i} = 100\,\% - \sum_{i=1}^{13} \underbrace{\frac{\tilde{w}_i(q) \cdot (1 - s_i(q_i, x_i))}{\tilde{W}(q)}}_{\text{Abzug von 100\,\% } d_i}$$
   - **Anzeige:** Ein gestapelter Balken der Top-Treffer-Merkmale + die **Top-3 Gründe für Abzüge $d_i$** (*„Warum nicht 100 %? −4,2 % wegen TrackTemp (38 °C vs. 29 °C), −2,8 % wegen TyreAge (18 vs. 15 Runden)“*) + ein explizites Badge, wenn der **`3× SC/VSC-Gewichtsboost`** aktiv war.

2. **Matched-Lap-Kontext & Historischer Strategie-Konsens im Fenster `[t_match, t_match + 2]`:**
   - Zeigt für jeden der Top-$k$ historischen Fälle (`Year`, `GrandPrix`, `Driver`, `Matched Lap / Total Laps`, `Similarity %`):
     - **Was tat das echte F1-Team damals?** Schlägt im historischen Rennverlauf desselben Fahrers nach, ob in `[Matched Lap, Matched Lap + 2]` ein Boxenstopp stattfand, welche Reifenmischung aufgezogen wurde und wie sich die Position 5 Runden später entwickelte ($\Delta \text{Pos}_{+5}$).
   - Aggregiert daraus die **ähnlichkeitsgewichtete CBR-Empfehlung** (z. B. *„4 der 5 ähnlichsten historischen Fälle (gewichteter Konsens: 82 %) stoppten innerhalb von 2 Runden auf Hard; mittlerer Positionsgewinn nach 5 Runden: +1,1 Plätze“*).

3. **Kontrastive Fall-Erklärung & Rang-Stabilitäts-Check:**
   - **Fall #1 vs. Fall #2:** Zeigt in einer Zeile, welches Merkmal Fall #1 den Vorsprung vor Fall #2 gegeben hat ($\Delta c_i = c_i^{(1)} - c_i^{(2)}$).
   - **Rang-Stabilität (Sensitivity to Weights):** Prüft automatisch, ob Fall #1 auch ohne den `3×`-SC-Boost (bzw. beim Weglassen des stärksten Einzelmerkmals) in den Top-2 bleibt → `Rank Stability: High / Boost-Dependent`.

4. **Kalibrierter CBR-Confidence-Score $C_{\text{CBR}}(q)$:**
   - Berechnet nach Abschnitt 8.4 aus mittlerer Top-$k$-Ähnlichkeit $D_k$ $\times$ gewichtetem Aktions-Konsens $(2 A_k - 1)$.

---

### 10.4 Bauplan Teil C: Unser eigener RL-Ansatz (`rl/`-Ordner)

Unser `rl/`-Ordner (`rl/agent.py`, `rl/env.py`, `rl/simulator.py`, `rl/evaluate_test.py`) ist methodisch am reichhaltigsten ausgestattet und fügt sich nahtlos als **Referenz-Benchmark** in dieselben 4 XAI-Ebenen ein:

1. **Multi-Paradigmen- & Multi-Seed-Triangulation (Layer 1):**
   - Wir besitzen für denselben 18-Feature-Zustand **drei verschiedene Lernparadigmen** + **3 Seeds (`42, 101, 202`)**:
     1. **`Maskable PPO` (`maskable_ppo_s{42,101,202}.pt`):** Liefert über die maskierte kategoriale Verteilung echte Aktionswahrscheinlichkeiten $\pi_\theta(a \mid s) \in [0, 100\,\%]$ **und** den geschätzten Zustandswert des Kritikers $V_\phi(s)$ (erwarteter Endpunktwert / Positions-Outcome ab jetzt).
     2. **`Masked Dueling DDQN` (`dueling_dqn_s{42,101,202}.pt`):** Zerlegt den Q-Wert architektonisch bereits im Netz (`DuelingDQNNet`, `rl/agent.py` Zeilen 18–45) exakt in
        $$Q(s, a) = \underbrace{V(s)}_{\text{Wie gut ist unsere Rennlage generell?}} + \underbrace{\tilde{A}(s, a)}_{\text{Relativer Vor-/Nachteil von Aktion } a}$$
        Das erlaubt eine **native Dueling-Erklärung** ohne jede Zusatzannahme: *„Deine aktuelle Rennlage hat Basiswert $V(s)$; `Pit Medium` hat gegenüber dem Schnitt der legalen Aktionen den Advantage $\tilde{A}(s, \text{Med}) = +1.84$.“*
     3. **`Historical Behavioral Cloning` (`bc_policy.pt`):** Zeigt als menschliche Referenz-Prior $P_{\text{human}}(a \mid s)$, was ein durchschnittlicher historischer F1-Kommandostand in dieser Lage getan hätte (*„Human Teams: 72 % Stay out vs. RL PPO: 89 % Pit Hard -> RL erkennt Undercut-Chance früher als historischer Schnitt“*).

2. **Gläserne FIA- & Wetter-Aktionsmaske (`env.action_masks()`):**
   - Anders als Benjamin und Victor maskiert `rl/env.py` illegale Aktionen (`Pit Inter/Wet` bei Trockenheit, `Pit Dry` bei Regen, Anti-Doppelstopp `TireAge < 2`, `Rule-D`-Pflichtwechsel auf zweite Trockenmischung gegen Rennende) **bereits hart im Policy-/Q-Kopf** (`-1e9`). XAI zeigt jede ausgegraute Aktion mit ihrem exakten Regelgrund (`[Masked: Dry Track]`, `[Masked: Anti-Double-Stop]`, `[Masked: FIA 2-Compound Rule]`).

3. **Physikalische Sekunden-Zerlegung des Simulators (`rl/simulator.py`):**
   - Unser Simulator modelliert Rundenzeit, Reifenverschleiß, Boxenverlust unter `Green / VSC / SC`, Verkehr (`Traffic Penalty`) und Strecken-Überholschwierigkeit (`CircuitOvertakeDifficulty`) explizit in **Sekunden**.
   - Für `Stay out` vs. `Best Pit` zerlegt XAI die Entscheidung in eine sofort prüfbare **Ingenieurs-Sekundenbilanz über die nächsten $H$ Runden**:
     $$\Delta t_{\text{net}}(H) = \underbrace{\Delta t_{\text{tire+compound}}(H)}_{\text{Reifen- & Mischungsgewinn (s)}} + \underbrace{\Delta t_{\text{SC-saving}}}_{\text{SC/VSC-Boxenersparnis (s)}} - \underbrace{t_{\text{pit loss}}}_{\text{Effektiver Boxenverlust (s)}} - \underbrace{\Delta t_{\text{traffic}}(H)}_{\text{Verkehrs-/Überholverlust (s)}}$$
   - Damit wird das RL-Netz nicht nur statistisch, sondern **kausal in Sekunden auf der Stoppuhr** erklärt!

4. **Gleiche Sensitivitäts-, Rollout- & Surrogate-Ebene (Layer 2–4):**
   - Kinematische Pit-Window-Kurve (`Lap + k, Tire Age + k`) über alle 3 Seeds (mit Konfidenzband!),
   - CRN-gepaarter Rollout im `F1StrategyEnv` bis zur Zielflagge,
   - Out-of-Sample Surrogate-Entscheidungsbaum (in `rl/evaluate_test.py` bereits mit **97,74 % Raw Fidelity** auf Tiefe 4 validiert; im XAI-Modul ergänzt um `Balanced Fidelity`, `Pit Precision` & `Pit Recall` auf exakt demselben 10-Feature-Schema wie Benjamin und Victor für direkten 1:1-Regelvergleich!).

---

### 10.5 Konkreter Modul- & Datei-Bauplan (Strikt nach `readable-minimal-code`, 0 Änderungen an Fremdcode)

#### Unantastbare Dateien (0 Änderungen garantiert)
- `dqn_sim/**` (Benjamins kompletter Ordner inkl. `advisor.py`, `env_v2.py`, Checkpoints)
- `RF+RL/**` (Victors kompletter Ordner inkl. `f1_env_en.py`, `sim_rf.pkl`, `dqn_f1_rf.zip`)
- `utils/cbr.py`, `utils/cbr_settings.py` & bestehende Einzelseiten `app/pages/cbr_approach.py`, `app/pages/dqn_approach.py`, `app/pages/rf_dqn_approach.py`
- `documentation/report.tex`

#### Geplante saubere Ziel-Struktur (nur unsere eigenen XAI-Dateien, sobald Umsetzung freigegeben wird)
1. **`utils/xai.py` (Kernlogik, linear & flach strukturiert, ~240–280 gut lesbare Zeilen, keine tiefen Klassen-Hierarchien):**
   - `load_xai_calibration(...)` — Lädt/cached einmalig die ECDF-Quantile (auf Validation-Split), die Multi-Seed-Handles (`dqn_nn s0..s3`, `dqn_rf s0..s1`, `rl s42/101/202`) und die Out-of-Sample-Surrogate-Bäume.
   - `explain_dqn_decision(...)` — Upgrade unserer bestehenden Schritt-1-Funktion um Regen-Inter-Bündelung, `effective_gap`-Clamping-Check, 2-Stufen-ECDF-Confidence + Seed-/RF-Tree-Stabilität + OOD-Gate + 1-Schritt-Weltmodell-Blick (`pace_nn/rf` bzw. `sim_rf.pkl`).
   - `explain_cbr_decision(...)` — Exakte additive Beitrags-/Abzugszerlegung ($c_i, d_i$), `3×`-Boost- & Rang-Stabilitätscheck, `[Matched Lap, +2]`-Strategie-Konsens & $C_{\text{CBR}}$.
   - `explain_our_rl_decision(...)` — `Maskable PPO` ($\pi_\theta, V_\phi$) + `Dueling DDQN` ($V, \tilde{A}$) + `BC` Human-Prior + 3-Seed-Konsens + Action-Mask-Gründe + Sekunden-Bilanz.
   - `compute_pit_window_and_tipping_points(...)` — Kinematische Projektion (`Lap+k, Age+k`), 1D-Schwellenwerte & `3 × 10` (`Track Status × Tire Age`)-Strategiematrix.
   - `compare_crn_rollouts(...)` — Gepaarter `Box now` vs. `Stay out`-Rollout bis Rennende (mit CRN-Seeds für Victor & Cross-Simulator-Check für Benjamin).

2. **`app/pages/explainability_overview.py` (Übersichtliche 2-Zonen-UI ohne Überladung):**
   - **Oben (bereits gebaut & beibehalten):** Schlanke Top-Leiste + `@st.dialog("Race Settings")` + kompaktes 3-Zeilen-Live-Cockpit.
   - **Zone 1 (Sofort-Überblick nebeneinander):** Kompakte Verdict-Cards für **Benjamin (NN & RF)**, **Victor (RF+RL)**, **CBR** und **Unser RL (PPO/DDQN)** mit Empfehlung, 1-Satz-Warum, kalibriertem Confidence-Score + Seed/Consensus-Badge und ehrlichem Warnhinweis bei `Rule Override` / `Gap Clamped` / `OOD`.
   - **Zone 2 (4 klare Analyse-Tabs bei Bedarf):**
     1. `Local Why & World-Model Check`
     2. `Pit-Window Forecast & Tipping Points`
     3. `What-If Race Rollout (Box vs. Stay)`
     4. `Global Surrogate Rules & Model Audit`

---

### 10.6 Schritt-für-Schritt-Reihenfolge für eine spätere Umsetzung (erst nach expliziter Freigabe)

1. **Meilenstein 1 — Kalibrierte Confidence & Weltmodell-Check (Benjamin & Victor):**
   ECDF-Quantile + Benjamins 4/2 Seeds + Victors `sim_rf`-Baumvarianz + Gap-Clamping-/Regen-Diagnose in `explain_dqn_decision` einbauen und auf den bestehenden 3 Karten prüfen.
2. **Meilenstein 2 — CBR & Unser `rl/`-Ordner in Zone 1 ergänzen:**
   Exakte CBR-Zerlegung (+ `[t, t+2]`-Konsens & $C_{\text{CBR}}$) sowie unsere `rl/`-Karte (`PPO/DDQN/BC` + 3 Seeds + Sekunden-Bilanz) danebenstellen.
3. **Meilenstein 3 — Tab 2 (Kinematisches Pit-Window, 1D-Kipp-Punkte & `Tire Age × Track Status`-Matrix):**
   Zeigt live, in welcher Runde das Boxenfenster aufgeht und wie stark SC/VSC die Schwelle verschiebt.
4. **Meilenstein 4 — Tab 3 (CRN-gepaarter Rollout `Box Now` vs. `Stay Out` + Cross-Simulator-Check):**
   Beweist die langfristige Auswirkung der Entscheidung bis zur Zielflagge ohne Zufalls-SC-Artefakte.
5. **Meilenstein 5 — Tab 4 (Out-of-Sample Surrogate-Regelbäume & Globales Modell-Audit):**
   Tiefe-3/4-`IF–THEN`-Bäume auf `master_race_splits_70_15_15.csv` mit `Balanced Fidelity`, `Pit Precision`, `Pit Recall` und ehrlicher Gegenüberstellung aller Modell-Stärken und -Schwächen für Bericht und Präsentation.
