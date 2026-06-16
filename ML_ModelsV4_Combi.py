# ==============================================================================
# HYBRID ARCHITECTURE DECLARATION
# ==============================================================================
# Layers 1 through 3 of this module (BacktrackingValidator, NarrativeProcessor, 
# RAIDFeatureExtractor) constitute legacy data-processing infrastructure 
# engineered by the author during a prior academic module (COM5004).
# 
# Layer 4 (FinancialTriageClassifier) and the automated RFECV implementation 
# are entirely novel architectures engineered specifically for this COM5001 
# submission. This demarcation strictly isolates the discrete classification 
# evaluation from the foundational feature extraction pipeline.
# ==============================================================================
"""
FILE: ML_ModelsV4_Combi.py (UNIFIED APEX ENGINE + RFECV)
AUTHOR: Brayden Louis Smith (22326622)
MODULE: COM5001 Computer Science

This module constructs the Unified Apex Engine and RFECV methodologies.
It executes the analytical pivot from continuous regression to discrete, 
cost-sensitive classification to map exogenous tail-risk events. The architecture 
bypasses traditional forecasting to identify whether an impending volatility shock 
requires costly protective hedging.
"""

# --- SYSTEM IMPORTS & DEPENDENCIES ---
import numpy as np              
import pandas as pd             
import json                     
import os                       
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold
import warnings

warnings.filterwarnings('ignore') 

# --- LAYER 1: DATA VALIDATION & CALIBRATION ---

class BacktrackingValidator:
    """
    Evaluates historical return distributions against continuous semantic tensors.
    Calculates dynamic optimism and pessimism scalar biases based on historical 
    volatility thresholds to prevent narrative over-fitting.
    """
    def __init__(self, lookback_window: int = 1):
        self.window = lookback_window

    def run_calibration(self, df: pd.DataFrame) -> tuple:
        """Derives scaling multipliers to adjust for inherent market sentiment bias."""
        if len(df) < self.window + 10: return 1.0, 1.0 
        
        df_calib = df.copy()
        if 'RAID_Score' not in df_calib.columns: return 1.0, 1.0

        df_calib['Future_Return'] = df_calib['Close'].pct_change(periods=self.window).shift(-self.window)
        df_calib.dropna(subset=['Future_Return', 'RAID_Score'], inplace=True)
        
        baseline_vol = df_calib['Future_Return'].std()
        hurdle = max(0.002, baseline_vol * 0.50)
        
        tp = len(df_calib[(df_calib['RAID_Score'] > 0.1) & (df_calib['Future_Return'] > hurdle)])
        fp = len(df_calib[(df_calib['RAID_Score'] > 0.1) & (df_calib['Future_Return'] < -hurdle)])
        tn = len(df_calib[(df_calib['RAID_Score'] < -0.1) & (df_calib['Future_Return'] < -hurdle)])
        fn = len(df_calib[(df_calib['RAID_Score'] < -0.1) & (df_calib['Future_Return'] > hurdle)])

        optimism_scalar = 1.0
        pessimism_scalar = 1.0
        
        total_pos_signals = tp + fp
        if total_pos_signals > 5:
            fp_rate = fp / total_pos_signals
            if fp_rate > 0.5: optimism_scalar = max(0.5, 1.0 - (fp_rate - 0.5)) 
        
        total_neg_signals = tn + fn
        if total_neg_signals > 5:
            fn_rate = fn / total_neg_signals
            if fn_rate > 0.4: pessimism_scalar = max(0.5, 1.0 - (fn_rate - 0.4))

        return optimism_scalar, pessimism_scalar

# --- LAYER 2: NLP SEMANTIC PROCESSING ---

class NarrativeProcessor:
    """
    Translates raw FinBERT natural language sentiment tensors into institutional signal strength.
    Incorporates domain-specific weighting to separate algorithmic noise from primary 
    regulatory and clinical sources.
    """
    def __init__(self):
        self.god_tier = ['astrazeneca.com', 'londonstockexchange.com', 'sec.gov', 'gov.uk', 'fda.gov', 'clinicaltrials.gov', 'ema.europa.eu']
        self.pro_tier = ['bloomberg', 'reuters', 'ft.com', 'wsj.com', 'finance.yahoo', 'marketwatch', 'cnbc', 'fierce pharma', 'biopharma', 'statnews', 'pharmatimes']

    def calculate_signal_strength(self, url: str, raw_sentiment: float, opt_bias: float = 1.0, pess_bias: float = 1.0) -> float:
        """Applies deterministic multiplier logic to text sentiment logits based on domain provenance."""
        url = url.lower() if url else ""
        weight = 1.0 
        source_type = "STREET"
        
        if any(domain in url for domain in self.god_tier):
            weight = 3.0
            source_type = "GOD"
        elif any(domain in url for domain in self.pro_tier):
            weight = 1.5
            source_type = "PRO"
        elif url == "":
            weight = 1.0 
        else:
            weight = 0.5 
            
        bias_multiplier = 1.0
        if raw_sentiment < -0.1: 
            if source_type == "GOD": bias_multiplier = 2.0 
            elif source_type == "PRO": bias_multiplier = 1.2 
        elif raw_sentiment > 0.1: 
            if source_type == "GOD": bias_multiplier = 0.8 
            elif source_type == "STREET": bias_multiplier = 0.5 

        calibration = opt_bias if raw_sentiment > 0 else pess_bias
        if abs(raw_sentiment) < 0.08: return 0.0
        final_signal = raw_sentiment * weight * bias_multiplier * calibration
        return max(-1.0, min(1.0, final_signal))

# --- LAYER 3: FEATURE EXTRACTION & TENSOR ALIGNMENT ---

class RAIDFeatureExtractor:
    """
    Ingests the pre-engineered Memory_Pharma dataset containing historically aligned 
    OHLCV pricing, global macroeconomic Z-scores, and semantic sentiment tensors.
    Applies cognitive decay functions to model the temporal half-life of information shocks.
    """
    def __init__(self, storage_dir: str = "."):
        self.node_a = os.path.join(storage_dir, "Memory_Node_A.json")
        self.node_b = os.path.join(storage_dir, "Memory_Node_B.json")
        self.narrative_engine = NarrativeProcessor()

    def load_consensus_data(self) -> dict:
        try:
            with open(self.node_a, 'r') as f: return json.load(f)
        except:
            try:
                with open(self.node_b, 'r') as f: return json.load(f)
            except: return {}

    def inject_raid_features(self, df: pd.DataFrame, company_name: str) -> pd.DataFrame:
        """Aligns continuous semantic streams to discrete trading dates, calculating cognitive decay parameters."""
        memory = self.load_consensus_data()
        if not memory: company_mem = {}
        else: company_mem = memory.get(company_name, {})

        split_idx = int(len(df) * 0.85)
        train_df = df.iloc[:split_idx].copy()
        
        validator = BacktrackingValidator(lookback_window=5)
        opt_bias, pess_bias = validator.run_calibration(train_df)
        
        start_date = df['Date'].min()
        end_date = df['Date'].max()
        full_timeline = pd.date_range(start=start_date, end=end_date, freq='D')
        
        continuous_signals = []
        for dt in full_timeline:
            d_str = dt.strftime('%Y-%m-%d')
            entry = company_mem.get(d_str, {})
            raw_val = float(entry.get('Semantic_Value', 0.0))
            source_url = entry.get('Source', '')
            val = self.narrative_engine.calculate_signal_strength(source_url, raw_val, opt_bias, pess_bias)
            continuous_signals.append(val)

        cognitive_stream = []
        current_memory = 0.0
        DECAY_SILENCE = 0.40     
        DECAY_REINFORCE = 0.99   
        
        for signal in continuous_signals:
            if signal != 0 and (np.sign(signal) == np.sign(current_memory)):
                current_memory = (current_memory * DECAY_REINFORCE) + signal
            elif signal != 0:
                current_memory = (current_memory * 0.50) + signal
            else:
                current_memory *= DECAY_SILENCE
            current_memory = max(-5.0, min(5.0, current_memory))
            cognitive_stream.append(current_memory)
            
        temp_df = pd.DataFrame({'Calendar_Date': full_timeline, 'RAID_Raw': continuous_signals, 'RAID_Score': cognitive_stream})
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
        df_trading_dates = df[['Date']].rename(columns={'Date': 'Trading_Date'}).sort_values('Trading_Date')
        
        mapped_temp = pd.merge_asof(temp_df.sort_values('Calendar_Date'), df_trading_dates, left_on='Calendar_Date', right_on='Trading_Date', direction='forward')
        mapped_temp = mapped_temp.dropna(subset=['Trading_Date'])
        temp_agg = mapped_temp.groupby('Trading_Date').agg({'RAID_Raw': 'sum', 'RAID_Score': 'last'}).reset_index()
        temp_agg.rename(columns={'Trading_Date': 'Date'}, inplace=True)
        df = pd.merge(df, temp_agg, on='Date', how='left')
        return df

# --- LAYER 4: CLASSIFICATION ARCHITECTURE & ABLATION FRAMEWORK ---

class FinancialTriageClassifier:
    """
    Executes the comparative ablation framework. Maintains three distinct mathematical 
    paradigms to evaluate discrete risk tier boundaries.
    
    1. Logistic Regression: Parametric baseline control. Highly resistant to dimensional sparsity.
    2. Random Forest: Non-linear ensemble evaluator. Bypasses strict feature standardisation via orthogonal decision trees.
    3. Support Vector Classifier (RBF): Primary target architecture. Mathematically maximises the geometric margin of safety between overlapping risk clusters.
    """
    def __init__(self, storage_dir: str = "."):
        self.scaler = StandardScaler()
        self.models = {
            "Logistic_Baseline": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
            "Ensemble_Tree": RandomForestClassifier(n_estimators=200, max_depth=5, class_weight='balanced', random_state=42),
            "Hyperplane_SVC": SVC(kernel='rbf', class_weight='balanced', random_state=42, probability=True)
        }
        
        self.features_full = [
            'RSI', 'Vol_State', 'RAID_Score', 'MACD', 'RVOL', 
            'Momentum_5', 'Momentum_20', 'Vol_Regime',
            'Sentiment_Shock', 'Sentiment_ExpDecay',
            'Macro_VIX_Z', 'Macro_VIX_Z_Lag5', 'Macro_Yield_Z', 
            'Macro_Crude_Z', 'Macro_DXY_Z', 'Macro_RAID_Score'
        ]
        self.features_reduced = [
            'RSI', 'Vol_State', 'Sentiment_ExpDecay', 'Macro_VIX_Z', 'Macro_Crude_Z'
        ]
        self.raid_bridge = RAIDFeatureExtractor(storage_dir=storage_dir)

    def prepare_data(self, df: pd.DataFrame, company_name: str, mode: str, target_col: str = 'Close') -> tuple:
        """
        Constructs the multi-dimensional feature tensor and executes discrete target binning.
        
        MATHEMATICAL UTILITY:
        - Absolute prices are inherently non-stationary. This function derives stationary 
          momentum (Momentum_5, Momentum_20) and relative volatility vectors (Vol_Regime).
        - To map exogenous tail-risk, continuous returns are binned into discrete classes. 
          The Priority 1 boundary is strictly enforced at >3.0% absolute volatility.
        - Priority 1 events are statistically rare, creating severe class imbalance. This is 
          rectified downstream by passing `class_weight='balanced'` to the cost functions, 
          inversely penalizing minority class misclassifications.
        """
        data = df.copy()
        data = self.raid_bridge.inject_raid_features(data, company_name)
        
        exp1 = data['Close'].ewm(span=12, adjust=False).mean()
        exp2 = data['Close'].ewm(span=26, adjust=False).mean()
        data['MACD'] = ((exp1 - exp2) / exp2) * 100
        
        data['RVOL'] = data['Volume'] / data['Volume'].rolling(window=20).mean() if 'Volume' in data.columns else 1.0
        data['RVOL'] = data['RVOL'].fillna(1.0)
        data['Momentum_5'] = data['Close'].pct_change(5)
        data['Momentum_20'] = data['Close'].pct_change(20)
        data['Vol_Regime'] = data['Volatility'] / (data['Volatility'].rolling(252).mean() + 1e-9)
        data['Sentiment_Shock'] = np.where(np.abs(data['Semantic_Delta']) > data['Semantic_Delta'].std() * 2, data['Semantic_Delta'], 0)
        data['Sentiment_ExpDecay'] = data['Semantic_Value'].ewm(span=5).mean()

        macro_cols = ['Macro_Crude', 'Macro_DXY', 'Macro_VIX', 'Macro_Yield']
        for feat in macro_cols:
            if feat in data.columns:
                roll_mean = data[feat].rolling(window=252, min_periods=30).mean()
                roll_std = data[feat].rolling(window=252, min_periods=30).std()
                data[f'{feat}_Z'] = ((data[feat] - roll_mean) / (roll_std + 1e-9)).fillna(0)

        safe_target = np.maximum(data[target_col], 1e-4)
        data['Future_Move_Pct'] = (np.log(safe_target.shift(-5) / safe_target) * 100).abs()
        data['Future_Move_Pct'] = data['Future_Move_Pct'].replace([np.inf, -np.inf], np.nan)
        
        if mode in ["v1_target", "v3_apex", "v4_auto_rfecv"]:
            p1_thresh = 3.0
        else:
            p1_thresh = 4.0

        conditions = [
            (data['Future_Move_Pct'] > p1_thresh),
            (data['Future_Move_Pct'] >= 1.5) & (data['Future_Move_Pct'] <= p1_thresh),
            (data['Future_Move_Pct'] < 1.5)
        ]
        choices = [1, 2, 3]
        data['Triage_Class'] = np.select(conditions, choices, default=3)
            
        data.dropna(inplace=True)
        active_features = self.features_reduced if mode in ["v2_dim_red", "v3_apex"] else self.features_full
        
        return data[active_features], data['Triage_Class'], data['Date']

    def evaluate_triage(self, df: pd.DataFrame, company_name: str, optimization_mode: str = "baseline") -> dict:
        """
        Executes standardisation, dynamic feature pruning, and non-linear classification modeling.
        
        MATHEMATICAL UTILITY (RFECV):
        - When v4_auto_rfecv is active, this function deploys Recursive Feature Elimination 
          with Cross-Validation. It utilizes an agnostic Random Forest to evaluate feature 
          weights independently of Euclidean distance constraints.
        - It partitions the tensor via StratifiedKFold(K=5) to preserve extreme minority 
          classes, optimizing strictly for the 'f1_weighted' metric. Redundant vectors are 
          purged to prevent RBF kernel distortion.
        """
        subset = df[df['Company'] == company_name].copy()
        if len(subset) < 10: return {}

        X, y_triage, dates = self.prepare_data(subset, company_name, mode=optimization_mode)
        split_idx = int(len(X) * 0.85)     
        X_train, y_train = X.iloc[:split_idx], y_triage.iloc[:split_idx]
        X_test, y_test = X.iloc[split_idx:], y_triage.iloc[split_idx:]
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        if optimization_mode == "v4_auto_rfecv":
            rf_evaluator = RandomForestClassifier(n_estimators=100, max_depth=5, class_weight='balanced', random_state=42)
            selector = RFECV(estimator=rf_evaluator, step=1, cv=StratifiedKFold(5), scoring='f1_weighted')
            selector.fit(X_train_scaled, y_train)
            
            surviving_features = np.array(self.features_full)[selector.support_]
            print(f"\n      [RFECV ENGINE] Dynamically purged {len(self.features_full) - selector.n_features_} noisy features.")
            print(f"      [RFECV ENGINE] Surviving Signal Anchors: {list(surviving_features)}")
            
            X_train_scaled = selector.transform(X_train_scaled)
            X_test_scaled = selector.transform(X_test_scaled)
        
        eval_results = {}
        for model_name, model in self.models.items():
            model.fit(X_train_scaled, y_train)
            
            # =====================================================================
            # ASYMMETRIC PROBABILITY THRESHOLDING PROTOCOL
            # =====================================================================
            # Institutional risk desks require high mathematical conviction to execute 
            # capital-intensive hedges. Rather than using the default 50% boundary, 
            # this block extracts the raw probability array. If Priority 1 conviction 
            # is < 65%, the signal is mathematically suppressed (-1.0) and downgraded 
            # to a False Negative to eliminate frictional capital drag.
            # =====================================================================
            if optimization_mode in ["v3_apex", "v4_auto_rfecv"]:
                probs = model.predict_proba(X_test_scaled)
                classes = model.classes_
                p1_idx = np.where(classes == 1)[0][0] if 1 in classes else -1
                    
                y_pred = []
                for p in probs:
                    if p1_idx != -1 and p[p1_idx] >= 0.65:
                        y_pred.append(1)
                    else:
                        p_temp = np.copy(p)
                        if p1_idx != -1: p_temp[p1_idx] = -1.0
                        y_pred.append(classes[np.argmax(p_temp)])
            else:
                y_pred = model.predict(X_test_scaled)
                
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            matrix = confusion_matrix(y_test, y_pred, labels=[1, 2, 3])
            eval_results[model_name] = {"Classification_Report": report, "Confusion_Matrix": matrix}
            
        return eval_results
# ==============================================================================
# HYBRID ARCHITECTURE DECLARATION
# ==============================================================================
# Layers 1 through 3 of this module (BacktrackingValidator, NarrativeProcessor, 
# RAIDFeatureExtractor) constitute legacy data-processing infrastructure 
# engineered by the author during a prior academic module (COM5004).
# 
# Layer 4 (FinancialTriageClassifier) and the automated RFECV implementation 
# are entirely novel architectures engineered specifically for this COM5001 
# submission. This demarcation strictly isolates the discrete classification 
# evaluation from the foundational feature extraction pipeline.
# ==============================================================================