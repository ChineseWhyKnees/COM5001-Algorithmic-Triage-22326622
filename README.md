# COM5001: Discrete Classification of Financial Tail-Risk
**Author:** Brayden Louis Smith (22326622)  
**Module:** COM5001 Computer Science  
**Institution:** Buckinghamshire New University  

## Pipeline Descriptor (The Algorithmic Flow)
This architecture executes an analytical pivot from continuous regression to discrete, cost-sensitive classification. The objective is to identify whether an impending volatility shock requires costly protective hedging, bypassing the root-mean-square error (RMSE) penalties typical of standard forecasting.

The pipeline executes through six deterministic phases:

1. **Multi-Modal Data Ingestion & Engineering:** The system ingests the `Memory_Pharma` tensor, unifying endogenous OHLCV market data with exogenous global macroeconomic anchors (Yield, Crude, DXY, VIX Z-scores). It integrates neural network NLP outputs (FinBERT), calculating `Sentiment_ExpDecay` to model market memory half-life and `Sentiment_Shock` to isolate 2-sigma narrative anomalies.
2. **Discrete Target Binning:** Absolute continuous returns are binned into discrete risk tiers. The system enforces a strict boundary for Priority 1 (Critical Risk), defined as an absolute volatility shock exceeding >3.0%. Severe class imbalance is rectified downstream via cost-sensitive algorithmic penalisation (`class_weight='balanced'`).
3. **Dynamic Dimensionality Reduction (RFECV):** To satisfy the Support Vector Classifier’s requirement for a non-collinear Euclidean space, a Random Forest evaluator systematically prunes redundant and lagging market vectors via Stratified 5-Fold Cross-Validation, optimising exclusively for the `f1_weighted` metric.
4. **Margin Maximisation (The Classifier):** A Support Vector Classifier (SVC) utilising a Radial Basis Function (RBF) kernel projects the surviving signal anchors into an infinite-dimensional space. It mathematically maximises the geometric margin of safety between overlapping risk clusters.
5. **Asymmetric Probability Thresholding:** The pipeline bypasses standard 50% binary classification. It extracts raw probability arrays and enforces a strict 65% mathematical conviction boundary. Signals failing this threshold are actively downgraded to False Negatives to suppress Type I errors (False Positives).
6. **Fiduciary Translation (HER):** Abstract statistical outputs (Confusion Matrices) are translated into institutional parameters. The Hedging Efficiency Ratio (HER) calculates physical capital preservation (mitigating a 6.2% Expected Shortfall) against explicit frictional drag (put premiums, Vega expansion, and execution slippage).

## Architecture Overview
This repository contains the quantitative evaluation suite for the COM5001 assignment. The system executes a comparative ablation study across three machine learning architectures.

### Assessed Architecture (COM5001)
The primary intellectual property for this submission is isolated within two files:
1. `ML_ModelsV4_Combi.py`: Contains the `FinancialTriageClassifier`. Houses the mathematical logic for discrete target binning, the RFECV dimensionality reduction engine, and the Asymmetric Probability Thresholding protocol.
2. `Triage_Evaluator.py`: The interactive execution harness. Handles the generation of the 2x2 Unified Dashboards and executes the Hedging Efficiency Ratio (HER) fiduciary translation.

### Legacy Infrastructure (COM5004)
To ensure the pipeline compiles successfully, the repository includes legacy data-ingestion modules engineered by the author during a prior module. These files are provided strictly as infrastructure and are not subject to COM5001 assessment:
* `ML_Data_EngineV2.py`
* `ML_Memory_BlockV2.py`

## Quick Start / Execution Protocol

**1. Install Dependencies**
Ensure you are operating in a Python 3.10+ environment, then install the required quantitative and NLP libraries:
```bash
pip install -r requirements.txt
