<div align="center">

# Echo Influence: ICU Sepsis Early Warning System

**A resource-aware clinical triage pipeline combining a PyTorch Temporal Transformer and XGBoost for early septic shock prediction and dynamic ICU bed allocation.**

[![PyTorch](https://img.shields.io/badge/Perception_Layer-PyTorch_Transformer-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/Decision_Layer-XGBoost-1D4ED8?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![Dataset](https://img.shields.io/badge/Dataset-PhysioNet_2019-0F766E?style=for-the-badge)](https://physionet.org/content/challenge-2019/1.0.0/)
[![Validation](https://img.shields.io/badge/Monte_Carlo-50k_Simulations-15803D?style=for-the-badge)](#validation--triage-simulation)

</div>

---

## Overview

In high-acuity Intensive Care Units (ICUs), clinical deterioration from sepsis often occurs silently hours before acute shock, while physical bed capacity remains strictly constrained. **Echo Influence** addresses both challenges by pairing longitudinal physiological representation learning with **dynamic relative risk ranking**—predicting septic shock **6–9 hours prior to clinical onset** and prioritizing patients when critical patients outnumber available ICU beds.

---

## System Architecture

```mermaid
flowchart LR
    A["PhysioNet 2019 Vitals & Labs<br/>(96-Hour Irregular Time-Series)"] --> B["Temporal Imputation &<br/>Clinical Feature Engineering"]
    B --> C["Perception Layer<br/>PyTorch Temporal Transformer"]
    C --> D["Decision Layer<br/>XGBoost Risk Scorer"]
    D --> E["Echo Influence Triage Engine<br/>Dynamic Relative Ranking & Bed Allocation"]
```

1. **Perception Layer (PyTorch Temporal Transformer):** Processes up to 96-hour patient vital and laboratory sequences using self-attention to capture non-linear physiological decay across missing and irregularly sampled clinical measurements.
2. **Decision Layer (XGBoost Classifier):** Combines learned temporal trajectory representations with engineered clinical deltas and rolling statistics to produce calibrated early-warning risk scores 6–9 hours ahead of onset.
3. **Resource-Aware Triage Engine (Dynamic Relative Ranking):** Rather than relying on static binary thresholds alone, patients are ranked dynamically within active ICU cohorts to optimize bed allocation under strict physical capacity limits (e.g., allocating 4 available ICU beds among 6 high-risk patients).

---

## Key Highlights

* **Early Clinical Horizon:** Targets septic shock detection **6–9 hours prior to onset**, providing an actionable intervention window for fluid resuscitation and antimicrobial therapy.
* **Hybrid Sequence + Tabular Modeling:** Leverages Transformer attention for long-range temporal context alongside gradient-boosted decision trees for sharp tabular clinical thresholds.
* **Capacity-Constrained Triage:** Explicitly models real-world ICU bottlenecks through cohort-level relative ranking rather than isolated per-patient predictions.

---

## Validation & Triage Simulation

To evaluate clinical utility under realistic hospital bottlenecks, the trained pipeline was stress-tested across a **50,000-run Monte Carlo ICU triage simulation** with randomized patient arrivals and strict bed-capacity constraints:

| Evaluation Metric | Result |
| :--- | :--- |
| **Early-Warning Prediction Window** | **6 – 9 hours** prior to clinical onset |
| **Monte Carlo Simulation Runs** | **50,000** capacity-constrained cohort trials |
| **Early-Warning Triage Recall** | **> 90%** |

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `sepsis_master_pipeline.ipynb` | End-to-end Jupyter notebook containing preprocessing, PyTorch Temporal Transformer training, XGBoost decision modeling, and 50k Monte Carlo triage simulation logs. |
| `models/` | Serialized XGBoost model artifacts, learned feature transformations, and inference mapping schemas. |

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/ArghyaMondal77/sepsis-early-warning-system.git
cd sepsis-early-warning-system

# Install core dependencies
pip install torch xgboost scikit-learn pandas numpy scipy matplotlib
```

Open `sepsis_master_pipeline.ipynb` to inspect the full training pipeline, evaluation metrics, and Monte Carlo triage simulation logs.