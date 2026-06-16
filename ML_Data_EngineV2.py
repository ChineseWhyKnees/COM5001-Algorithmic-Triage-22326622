# ==============================================================================
# DATA PROVENANCE DECLARATION
# ==============================================================================
# The primary data ingestion pipeline, NLP extraction mechanics (FinBERT), 
# and RAID-1 storage array used to compile the raw Memory_Pharma dataset 
# were engineered by the author during a prior academic module (COM5004).
# 
# This architecture strictly treats the foundational Memory_Pharma matrix 
# as a static, pre-existing resource. The algorithmic logic within this 
# module entirely isolates and evaluates the novel application of discrete 
# classification architectures, target binning strategies, and asymmetric 
# probability thresholding engineered specifically for the COM5001 submission.
# ==============================================================================

"""
FILE: ML_Data_EngineV2.py
AUTHOR: Brayden Louis Smith (22326622)
MODULE: COM5004 Machine Learning

This module serves as the primary data ingestion and quantitative formatting 
pipeline for the Cognitive Apex architecture. It bridges the gap between raw 
market feeds (yfinance), unstructured news text (Google RSS / newspaper3k), 
and the structured 16-dimensional matrix required by downstream models.

ARCHITECTURAL EVOLUTION:
    - [ORIGIN STATE]: Relied on basic absolute price ingestion and static 
      categorical sentiment variables, leading to severe heteroskedastic 
      scaling bias and temporal data leakage.
    - [APEX ARCHITECTURE]: Integrates stationary percentage returns, continuous 
      floating-point RAID memory mapping, and isolated macroeconomic Z-score 
      anchors (DXY, Yield, VIX, Crude). Enforces strict temporal alignment to 
      guarantee zero look-ahead bias.
"""

# ==============================================================================
# 1. LIBRARY IMPORTS
# ==============================================================================
import yfinance as yf
import pandas as pd
import numpy as np
from transformers import pipeline
import torch
import requests
import xml.etree.ElementTree as ET
import time
import os
import json
from datetime import datetime
from ML_Memory_BlockV2 import RAIDMemorySystem
from newspaper import Article

# ==============================================================================
# 2. SYSTEM CONSTANTS: TIERED CREDIBILITY MATRIX
# ==============================================================================
"""
TIERED_PUBLISHERS:
    A hardcoded hash map of mathematical dampeners applied to raw NLP outputs.
    
    ARCHITECTURAL JUSTIFICATION:
    The financial media ecosystem is inherently noisy. This matrix throttles 
    the semantic amplitude of extracted payloads based on provenance. 
    Tier 1 institutional originators (Bloomberg) retain a 1.0 multiplier, 
    while Tier 3 retail publishers (Motley Fool) are clamped to a 0.50 
    multiplier. This forces the downstream regressor to anchor predictions 
    in institutional conviction rather than speculative retail chatter.
"""
TIERED_PUBLISHERS = {
    "reuters": 1.0, "bloomberg": 1.0, "financial times": 1.0, 
    "wall street journal": 1.0, "investors business daily": 1.0,
    "cnbc": 1.0, "barron's": 1.0, "economist": 1.0, "dow jones": 1.0,
    "bbc": 0.75, "associated press": 0.75, "guardian": 0.75,
    "telegraph": 0.75, "independent": 0.75, "forbes": 0.75,
    "fortune": 0.75, "yahoo": 0.75, "marketwatch": 0.75, "sky news": 0.75,
    "motley fool": 0.5, "seeking alpha": 0.5, "zacks": 0.5,
    "morningstar": 0.5, "business insider": 0.5, "the times": 0.5,
    "fierce pharma": 0.5, "stat news": 0.5, "proactive investors": 0.5
}

# ==============================================================================
# 3. MODULE: LIVE INTELLIGENCE EXTRACTION (T0 SCRAPER)
# ==============================================================================

FINBERT_MODEL = None

def execute_finbert_scoring(texts: list) -> list:
    """
    Execute NLP inference on extracted T0 text payloads.
    
    This function instantiates the ProsusAI/finbert model securely into RAM, 
    processes the text array through the neural network pipeline, and calculates 
    the net continuous semantic float by subtracting the negative probability 
    tensor from the positive probability tensor.
    
    Parameters:
        texts (list): An array of full-text strings extracted via newspaper3k.
        
    Returns:
        list: A float array of raw, unweighted semantic scores (-1.0 to 1.0).
    """
    global FINBERT_MODEL
    if not texts:
        return []
        
    if FINBERT_MODEL is None:
        print("\n[NLP] Initialising FinBERT Neural Network (First-time load)...")
        device = 0 if torch.cuda.is_available() else -1
        FINBERT_MODEL = pipeline("sentiment-analysis", model="ProsusAI/finbert", device=device, top_k=None)
        print("[NLP] Model locked into RAM.\n")
    
    try:
        results = FINBERT_MODEL([t[:512] for t in texts], batch_size=8, truncation=True, padding=True)
    except Exception as e:
        print(f"   [ERROR] NLP Batch Inference failed: {e}")
        return []
    
    scores = []
    for res in results:
        pos_score = next((x['score'] for x in res if x['label'] == 'positive'), 0.0)
        neg_score = next((x['score'] for x in res if x['label'] == 'negative'), 0.0)
        scores.append(pos_score - neg_score)
            
    return scores

def get_live_sentiment(company_name: str, ticker_symbol: str = None, storage_dir: str = ".") -> float:
    """
    Execute the T0 Semantic Sync. 
    
    This function scrapes live daily news for a specific asset, evaluates the 
    credibility of the sources using the Tiered Credibility Matrix, extracts 
    the full text, routes it to FinBERT, and calculates Entropy Payloads 
    (Volatility, Positive/Negative Ratios). It then atomically commits these 
    vectors to the RAID-1 Triad via mutex locks.
    
    Parameters:
        company_name (str): Natural language name for API querying (e.g., "AstraZeneca").
        ticker_symbol (str, optional): The formal ticker for financial anchoring.
        storage_dir (str): The relative path to the sector-specific RAID memory folder.
        
    Returns:
        float: The weighted, mathematically dampened T0 semantic consensus score.
    """
    raid = RAIDMemorySystem(storage_dir=storage_dir)
    search_term = company_name.replace('&', '').replace(' ', '+')
    url = f"https://news.google.com/rss/search?q={search_term}+stock+news+when:7d&hl=en-GB&gl=GB&ceid=GB:en"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code != 200:
            return 0.0
            
        root = ET.fromstring(response.content)
        valid_payloads = []
        best_url = ""
        highest_weight = 0.0
        
        for item in root.findall('./channel/item'):
            title = item.find('title').text
            link = item.find('link').text 
            source_element = item.find('source')
            source_name = source_element.text.lower() if source_element is not None else ""
            
            # ALIGNMENT: Apply Tiered Matrix Weights
            assigned_weight = 0.0
            for pub, weight in TIERED_PUBLISHERS.items():
                if pub in source_name:
                    assigned_weight = weight
                    break
                    
            if assigned_weight == 0.0:
                continue
                
            # Log primary source for legacy tracking
            if assigned_weight > highest_weight:
                highest_weight = assigned_weight
                best_url = link
                
            # ALIGNMENT: Full-Text Newspaper3k Extraction
            try:
                article = Article(link)
                article.download()
                article.parse()
                text = article.text if len(article.text) > 200 else title
            except:
                text = title
                
            valid_payloads.append((text, assigned_weight))
        
        if not valid_payloads: 
            return 0.0
            
        print(f"   [INFO] Scanned and extracted {len(valid_payloads)} verified articles for {company_name}...")
        
        texts = [p[0] for p in valid_payloads]
        weights = [p[1] for p in valid_payloads]
        
        raw_scores = execute_finbert_scoring(texts)
        if not raw_scores: return 0.0
        
        weighted_scores = [score * w for score, w in zip(raw_scores, weights)]
        avg_sentiment = float(np.mean(weighted_scores))
        sentiment_char = 'X' if avg_sentiment > 0.15 else 'O' if avg_sentiment < -0.15 else '-'
        
        # ALIGNMENT: Entropy Payload
        sent_volatility = float(np.std(raw_scores)) if len(raw_scores) > 1 else 0.0
        pos_ratio = sum(1 for s in raw_scores if s > 0) / len(raw_scores)
        neg_ratio = sum(1 for s in raw_scores if s < 0) / len(raw_scores)

        # Financial Anchor
        ticker = ticker_symbol if ticker_symbol else company_name
        try:
            live_data = yf.Ticker(ticker).history(period="1d")
            current_price = round(live_data['Close'].iloc[-1], 2) if not live_data.empty else 0.0
        except:
            current_price = 0.0 
            
        today_str = datetime.now().strftime('%Y-%m-%d')
        
        # Atomic Write to RAID
        raid.commit_event(company_name, today_str, "Financial", str(current_price))
        raid.commit_event(company_name, today_str, "Semantic", sentiment_char)
        raid.commit_event(company_name, today_str, "Semantic_Value", float(round(avg_sentiment, 4)))
        raid.commit_event(company_name, today_str, "Semantic_Volatility", float(round(sent_volatility, 4)))
        raid.commit_event(company_name, today_str, "Positive_Ratio", float(round(pos_ratio, 4)))
        raid.commit_event(company_name, today_str, "Negative_Ratio", float(round(neg_ratio, 4)))
        
        if best_url:
            raid.commit_event(company_name, today_str, "Source", best_url)
        
        return avg_sentiment

    except Exception as e:
        print(f"   [ERROR] News Fetch Failed: {e}")
        return 0.0

def get_live_macro_sentiment() -> float:
    """
    Generate the sector-agnostic global `Macro_RAID_Score` for T0.
    
    Scrapes general economic data (e.g., Federal Reserve, Global Economy) to 
    evaluate systemic ambient sentiment. This provides the downstream Gaussian 
    Mixture Models with a global anchor to classify the active market regime.
    
    Returns:
        float: The net macro semantic score (-1.0 to 1.0).
    """
    global_dir = "Memory_Global"
    if not os.path.exists(global_dir):
        os.makedirs(global_dir)
    macro_path = os.path.join(global_dir, "Macro_RAID.json")

    url = "https://news.google.com/rss/search?q=Federal+Reserve+OR+Global+Economy+stock+news+when:1d&hl=en-GB&gl=GB&ceid=GB:en"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code != 200: return 0.0
            
        root = ET.fromstring(response.content)
        headlines = [item.find('title').text for item in root.findall('./channel/item') if item.find('title') is not None]
        headlines = headlines[:5] 
        
        if not headlines: return 0.0
            
        raw_scores = execute_finbert_scoring(headlines)
        if not raw_scores: return 0.0
        
        avg_sentiment = float(np.mean(raw_scores))
        sentiment_char = 'X' if avg_sentiment > 0.15 else 'O' if avg_sentiment < -0.15 else '-'
        
        today_str = datetime.now().strftime('%Y-%m-%d')
        macro_data = {}
        if os.path.exists(macro_path):
            try:
                with open(macro_path, 'r') as f: macro_data = json.load(f)
            except: pass
                
        macro_data[today_str] = {
            "Semantic": sentiment_char,
            "Semantic_Value": float(round(avg_sentiment, 4))
        }
        
        with open(macro_path, 'w') as f:
            json.dump(macro_data, f, indent=4)
            
        return avg_sentiment
    except Exception as e:
        print(f"   [ERROR] Live Macro Sync Failed: {e}")
        return 0.0
    
# ==============================================================================
# 4. MODULE: FEATURE ENGINEERING & MATRIX FORMATTING
# ==============================================================================

def add_semantic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate and append stationary quantitative momentum and volatility vectors.
    
    ARCHITECTURAL JUSTIFICATION:
        Absolute prices inherently carry heteroskedastic scaling bias. This method 
        translates raw price data into bounded oscillators (RSI) and calculates 
        the `Vol_State` Z-Score force vector. This guarantees the decision trees 
        evaluate momentum and volatility independently of an asset's nominal share price.
        
    Parameters:
        df (pd.DataFrame): The raw financial DataFrame containing 'Close' and 'Daily_Return' columns.
        
    Returns:
        pd.DataFrame: The enriched DataFrame containing 'RSI' and 'Vol_State' features.
    """
    # [A] RSI (Relative Strength Index) Calculation
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    df['RSI'] = df['RSI'].fillna(50) 
    
    # [B] VOLATILITY FORCE (Z-Score Standardisation)
    vol_ratio = df['Volatility'] / df['Volatility'].rolling(window=30).mean()
    raw_force = vol_ratio * df['Daily_Return']
    
    force_mean = raw_force.rolling(window=30).mean()
    force_std = raw_force.rolling(window=30).std()
    df['Vol_State'] = (raw_force - force_mean) / (force_std + 1e-9)
    
    df['Vol_State'] = df['Vol_State'].fillna(0.0)
    df['Sentiment'] = 0.0 # Legacy placeholder bypassed by upstream RAID integration
    
    return df

def get_clean_data(tickers: dict, start_date: str, end_date: str, storage_dir: str = ".") -> pd.DataFrame:
    """
    The Master Assembly Pipeline.
    
    Compiles the raw quantitative OHLCV data, global macroeconomic anchors, 
    and the offline RAID JSON semantic floats into a unified, temporally 
    aligned 16-dimensional predictive matrix.
    
    MECHANICS:
        1. Downloads raw OHLCV via the yfinance API.
        2. Normalises pricing anomalies (e.g., converting LSE GBX to GBP).
        3. Transforms absolute prices into stationary log returns.
        4. Calculates rolling 252-day Z-scores for macro anchors (Crude, VIX).
        5. Synchronises continuous semantic floats from the RAID array onto the Pandas index.
        
    Parameters:
        tickers (dict): A dictionary mapping natural company names to their ticker symbols.
        start_date (str): The genesis boundary for data extraction ('YYYY-MM-DD').
        end_date (str): The current T0 boundary ('YYYY-MM-DD').
        storage_dir (str): The relative path to the active sector's RAID directory.
        
    Returns:
        pd.DataFrame: The fully aligned, stationary quantitative and qualitative matrix.
    """
    print(f"--- Starting Ingest for {len(tickers)} Companies ---")
    all_data = []
    raid = RAIDMemorySystem(storage_dir=storage_dir) 
    
    for name, ticker in tickers.items():
        print(f"Downloading {name} ({ticker})...")
        try:
            dat = yf.Ticker(ticker).history(start=start_date, end=end_date, auto_adjust=True)
        except Exception as e:
            print(f"   [ERROR] Connection failed for {name}: {e}")
            continue
            
        if dat.empty: 
            print(f"   [WARN] No price data found for {name} (Check Date Range)")
            continue
            
        df = dat.copy()
        
        # LSE CURRENCY NORMALISATION (GBX to GBP)
        if str(ticker).endswith('.L'): 
            df[['Open', 'High', 'Low', 'Close']] /= 100
            
        # LOG RETURNS FOR STATIONARITY
        safe_close = np.maximum(df['Close'], 1e-4)
        df['Daily_Return'] = np.log(safe_close / safe_close.shift(1))
        df['Daily_Return'] = df['Daily_Return'].replace([np.inf, -np.inf], np.nan)
        df['Daily_Return'] = df['Daily_Return'].fillna(0.0)
        
        df['Volatility'] = df['Daily_Return'].rolling(window=30).std()
        
        df = add_semantic_features(df)
        df.index = df.index.tz_localize(None)
        
        # MACRO QUANTITATIVE ANCHORS (With Lead/Lag Logic)
        macro_tickers = {
            'Macro_Crude': 'BZ=F',      # Supply Chain Costs
            'Macro_DXY': 'DX-Y.NYB',    # Global Liquidity
            'Macro_VIX': '^VIX',        # Systemic Fear
            'Macro_Yield': '^TNX'       # Cost of Capital
        }
        for col_name, m_ticker in macro_tickers.items():
            try:
                m_data = yf.download(m_ticker, start=start_date, end=end_date, progress=False)['Close']
                if isinstance(m_data, pd.DataFrame): m_data = m_data.iloc[:, 0]
                df[col_name] = m_data.reindex(df.index).ffill().bfill()
                
                # Z-Score Standardisation
                roll_mean = df[col_name].rolling(window=252).mean()
                roll_std = df[col_name].rolling(window=252).std()
                z_score = (df[col_name] - roll_mean) / (roll_std + 1e-9)
                
                df[f"{col_name}_Z"] = z_score.fillna(0.0)
                df[f"{col_name}_Z_Lag5"] = z_score.shift(5).fillna(0.0)
                df[f"{col_name}_Z_Lag10"] = z_score.shift(10).fillna(0.0)
                
            except Exception as e:
                print(f"   [WARN] Failed to fetch {col_name}. Defaulting to 0.0")
                df[f"{col_name}_Z"] = df[f"{col_name}_Z_Lag5"] = df[f"{col_name}_Z_Lag10"] = 0.0
    
        # MACRO SEMANTIC INTERLAY
        macro_raid_path = os.path.join("Memory_Global", "Macro_RAID.json")
        df['Macro_RAID_Score'] = 0.0
        
        if os.path.exists(macro_raid_path):
            try:
                with open(macro_raid_path, 'r') as f:
                    macro_data = json.load(f)
                for date_idx in df.index:
                    d_str = date_idx.strftime('%Y-%m-%d')
                    if d_str in macro_data:
                        df.at[date_idx, 'Macro_RAID_Score'] = float(macro_data[d_str].get('Semantic_Value', 0.0))
            except json.JSONDecodeError:
                pass

        # CONTINUOUS RAID MAPPING (Synchronisation)
        memory = raid.get_consensus_memory(name)
        sentiment_series = pd.Series(0.0, index=df.index)
        
        for date_idx in df.index:
            date_str = date_idx.strftime('%Y-%m-%d')
            if date_str in memory:
                val = memory[date_str].get('Semantic_Value', 0.0)
                sentiment_series[date_idx] = float(val)
                
        df['Semantic_Value'] = sentiment_series
        df['Semantic_Delta'] = df['Semantic_Value'].diff().fillna(0.0)
        df['Company'] = name
        df['Ticker'] = ticker
        df = df.reset_index()
        
        all_data.append(df) 
    
    if not all_data: 
        return pd.DataFrame()
        
    master_df = pd.concat(all_data, ignore_index=True)
    
    print("--- Ingest Complete ---")
    return master_df
# ==============================================================================
# DATA PROVENANCE DECLARATION
# ==============================================================================
# The primary data ingestion pipeline, NLP extraction mechanics (FinBERT), 
# and RAID-1 storage array used to compile the raw Memory_Pharma dataset 
# were engineered by the author during a prior academic module (COM5004).
# 
# This architecture strictly treats the foundational Memory_Pharma matrix 
# as a static, pre-existing resource. The algorithmic logic within this 
# module entirely isolates and evaluates the novel application of discrete 
# classification architectures, target binning strategies, and asymmetric 
# probability thresholding engineered specifically for the COM5001 submission.
# ==============================================================================