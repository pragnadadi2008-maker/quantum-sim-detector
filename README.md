# Project UC-082: Hybrid Quantum-Classical SIM-Box Detector 🛡️📱

An enterprise Streamlit security operations center (SOC) web dashboard implementing a hybrid quantum-classical pipeline to detect telecommunication fraud, SIM-box bypass, and subscription anomalies using **Classical PCA** and a **PennyLane 2-Qubit Variational Quantum Circuit (VQC)**.

---

## Architecture Overview

```
 Telecom CSV Dataset (CDR Telemetry)
               │
               ▼
 Automated Preprocessing & Standardization (StandardScaler)
               │
               ▼
 PCA Dimensionality Reduction (PC1, PC2)
               │
               ▼
 Quantum State Encoding via PennyLane AngleEmbedding (Wires 0, 1)
               │
               ▼
 Variational Entangling Circuit (StronglyEntanglingLayers + Trained Weights)
               │
               ▼
 Quantum Observable Measurement (Pauli-Z Expectation <Z_0>)
               │
               ▼
 Calibrated Fraud Risk Probability [0.0, 1.0]
               │
               ▼
 Streamlit Command Center (Plotly Visualizations & Exportable CSV Registry)
```

---

## Features

1. **Dataset Ingestion & File Uploader**:
   - Sidebar file uploader supporting telecom CSV files with CDR metrics.
   - Built-in one-click **"Load Built-in Telecom Sample"** button (preloaded with 100 realistic subscriber profiles containing genuine traffic and high-risk SIM-box anomalies).
   - Dynamic synthetic generator fallback.

2. **Automated Preprocessing & PCA**:
   - Automatic detection of Subscriber ID / MSISDN columns.
   - Extraction of all numerical telecom telemetry features (`call_duration_avg_sec`, `calls_per_day`, `sms_per_day`, `distinct_cell_towers`, `imei_switch_count`, `international_call_ratio`, `failed_call_ratio`, `night_activity_ratio`).
   - Missing-value handling via median imputation and standard scaling.
   - PCA reduction to 2 principal components (`PC1`, `PC2`) with explained variance reporting and feature loading interpretability.

3. **PennyLane 2-Qubit Quantum Engine**:
   - Built on PennyLane's `default.qubit` statevector simulator.
   - **Explicit Gate Decomposition (Publication-Grade)**: Replaced high-level black-box templates with explicit elementary quantum gates:
     - Explicit $R_y$ angle embedding rotations on registers $Q_0$ and $Q_1$.
     - Explicit multi-parameter Euler rotations ($R_x, R_y, R_z$) per qubit wire.
     - Explicit Controlled-NOT ($\text{CNOT}$) entangling gates across $Q_0 \leftrightarrow Q_1$.
     - Pauli-Z expectation value measurement $\langle \sigma_z^0 \rangle$, mapped to calibrated fraud risk score $P(\text{Abuse}) \in [0.0, 1.0]$.
   - **Publication-Ready Matplotlib Visualization**: Rendered via `qml.draw_mpl()` using PennyLane's `'dark'` matplotlib style at high resolution (**`dpi=300`**), positioned alongside a plain-English academic breakdown.
   - Collapsible ASCII text gate notation expander for raw representation.

4. **Interactive Visualizations & Interpretability**:
   - High-contrast interactive scatter plot of $PC_1$ vs $PC_2$ color-coded by anomaly classification (`HIGH-RISK SIM ABUSE` vs `NORMAL SUBSCRIBER`).
   - Sized markers proportional to fraud risk score with rich hover tooltips.
   - Real-time decision boundary slider to adjust anomaly sensitivity.
   - **Live ROC Curve & Youden's J-Statistic Diagnostic**: Real-time statistical evaluation calculating True Positive Rate (Sensitivity), Specificity, and Youden's J index ($J = \text{Sensitivity} + \text{Specificity} - 1$), highlighting the active operational operating point and statistical optimal cutoff ($J^*$).
   - Risk score distribution histogram with dynamic cutoff lines.
   - **Publication-Grade PCA Feature Loadings Bar Chart**: Clean, color-coded Matplotlib horizontal bar chart (`figsize=(8, 4.5)`) isolating the top 10 most impactful features by absolute loading weight, mapping raw telemetry to readable labels, using red/orange for positive fraud drivers and blue for normal subscriber anchors, complete with an operational telecom analyst takeaway callout.
   - **Collapsible System Architecture & Quantum Rationale Expander**: Explains why the hybrid PCA + PennyLane VQC architecture was selected for NISQ-era feasibility, Hilbert space mapping, and non-linear fraud separation.

5. **Dynamic Exportable Results & Audit Registry**:
   - **Real-Time Slider Reactivity**: The subscriber registry, KPI summary cards, scatter plot coloring, and anomaly counts update instantly in real time when adjusting the sidebar risk score slider.
   - **Performance Caching**: Preprocessing and PennyLane quantum evaluations are cached via `@st.cache_data`, ensuring zero compute latency during threshold exploration.
   - **Dynamic Live Filtering**: Directly filters subscribers where `risk_score >= fraud_threshold` with live boundary status banners.
   - **Audit Export**: One-click download of filtered CSV audit reports with dynamic threshold metadata in filenames.

---

## Installation & Running

### 1. Install Dependencies
Make sure you have Python 3.9+ installed, then install required packages:
```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

The application will launch in your default web browser at `http://localhost:8501`.

---

## File Structure

```
quantum_sim_abuse/
├── app.py                     # Main Streamlit dashboard application
├── sample_telecom_data.csv    # Pre-calibrated sample telecom dataset (100 subscribers)
├── requirements.txt           # Python dependencies
└── README.md                  # Project UC-082 documentation
```
