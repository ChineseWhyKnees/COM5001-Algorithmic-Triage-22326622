"""
FILE: Triage_Evaluator.py
AUTHOR: Brayden Louis Smith (22326622)
MODULE: COM5001 Computer Science

This script operates as the interactive execution harness for the COM5001 submission.
It constructs the comparative ablation framework required to evaluate algorithmic 
triage methodologies across the proprietary Memory_Pharma matrix. The application
provides a command-line interface for risk desk administrators to evaluate assets, 
apply dynamic dimensionality reduction (RFECV), enforce asymmetric probability 
thresholds, and generate comprehensive multi-class visual dashboards. By executing 
this harness, the limits of continuous regression are bypassed in favour of discrete, 
cost-sensitive tail-risk classification.
"""

import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ML_Data_EngineV2 import get_clean_data
from ML_ModelsV4_Combi import FinancialTriageClassifier

# --- LAYER 1: TELEMETRY & STYLING UTILITIES ---
# Defines the ANSI escape sequences and terminal formatting functions
# required to maintain a structured, institutional console interface.

class Colors:
    """ANSI Escape Sequences for terminal styling."""
    HEADER  = '\033[95m'
    BLUE    = '\033[94m'
    CYAN    = '\033[96m'
    GREEN   = '\033[92m'
    WARNING = '\033[93m'
    FAIL    = '\033[91m'
    ENDC    = '\033[0m'
    BOLD    = '\033[1m'

def print_header(text: str) -> None:
    """Renders a standardised terminal header for section demarcation."""
    print(f"\n{Colors.HEADER}{'='*60}{Colors.ENDC}")
    print(f"   {Colors.BOLD}{text}{Colors.ENDC}")
    print(f"{Colors.HEADER}{'='*60}{Colors.ENDC}")

def wait_for_user() -> None:
    """Pauses thread execution until manual intervention."""
    input(f"\nPress {Colors.BOLD}Enter{Colors.ENDC} to return to Hub...")

# --- RUNTIME CONFIGURATION ---
# Static mapping of the target pharmaceutical sector and the storage 
# path for the 16-dimensional Memory_Pharma tensor.

TARGET_SECTOR = {
    "AstraZeneca": "AZN.L", 
    "GSK": "GSK.L", 
    "Hikma": "HIK.L", 
    "Smith & Nephew": "SN.L", 
    "Spire Healthcare": "SPI.L", 
    "Oxford BioMedica": "OXB.L" 
}
STORAGE_PATH = "Memory_Pharma"

# --- LAYER 2: UNIFIED VISUAL REPORT GENERATOR ---
# This function deterministically translates abstract confusion matrix outputs 
# into institutional financial parameters. It generates the composite dashboards
# that expose the phenomenon of "Institutional Inertia" in mega-cap equities 
# versus the high-precision signal extraction in mid-cap volatile assets.

def generate_comparative_visuals(df: pd.DataFrame, triage_engine, targets: list):
    """
    Executes the visual translation layer. Bypasses standard discrete classification
    outputs to map performance directly against the Hedging Efficiency Ratio (HER).
    """
    print(f"\n{Colors.WARNING}> INFO: Initialising Unified Visual Report Generator...{Colors.ENDC}")
    
    for company_name in targets:
        print(f"   Generating unified dashboard for {company_name}...")
        
        baseline_results = triage_engine.evaluate_triage(df, company_name, optimization_mode="baseline")
        if not baseline_results:
            continue
            
        apex_results = triage_engine.evaluate_triage(df, company_name, optimization_mode="v3_apex")
        model_target = "Hyperplane_SVC" if company_name == "Oxford BioMedica" else "Logistic_Baseline"
        
        try:
            base_cm = baseline_results[model_target]['Confusion_Matrix']
            base_report = baseline_results[model_target]['Classification_Report']
            apex_cm = apex_results[model_target]['Confusion_Matrix']
            apex_report = apex_results[model_target]['Classification_Report']
        except KeyError:
            continue

        # --- UNIFIED DASHBOARD SETUP ---
        # Constructs the 2x2 multi-plot framework required for the final ablation submission.
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Algorithmic Triage Performance Dashboard: {company_name}', fontsize=18, fontweight='bold', y=0.98)
        labels = ['P1 (Critical)', 'P2 (Urgent)', 'P3 (Routine)']

        # 1. Top Left: Baseline Confusion Matrix
        # Visualises the uncalibrated model's tendency to generate severe False Positives.
        sns.heatmap(base_cm, annot=True, fmt='d', cmap='Reds', ax=axes[0, 0], xticklabels=labels, yticklabels=labels, cbar=False)
        axes[0, 0].set_title('Baseline (50% Threshold)\nHigh False Positives', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Actual Market State', fontweight='bold')
        axes[0, 0].set_xlabel('Predicted Market State', fontweight='bold')

        # 2. Top Right: V3 Apex Confusion Matrix
        # Visualises the impact of the 65% probability threshold and RFECV noise filtration.
        sns.heatmap(apex_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1], xticklabels=labels, yticklabels=labels, cbar=False)
        axes[0, 1].set_title('V3 Apex (65% Threshold & RFECV)\nPrecision Optimized', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Predicted Market State', fontweight='bold')

        # 3. Bottom Left: Precision vs Recall Bar Chart
        # Isolates performance entirely to the minority Priority 1 class.
        def extract_p1(report):
            if '1' in report: return report['1']['precision'], report['1']['recall']
            elif '1.0' in report: return report['1.0']['precision'], report['1.0']['recall']
            else: return 0.0, 0.0

        b_prec, b_rec = extract_p1(base_report)
        a_prec, a_rec = extract_p1(apex_report)
        metrics_df = pd.DataFrame({
            'Mode': ['Baseline', 'Baseline', 'V3 Apex', 'V3 Apex'],
            'Metric': ['Precision (Trust)', 'Recall (Capture)', 'Precision (Trust)', 'Recall (Capture)'],
            'Score': [b_prec, b_rec, a_prec, a_rec]
        })
        
        sns.barplot(x='Mode', y='Score', hue='Metric', data=metrics_df, palette=['#e74c3c', '#3498db'], ax=axes[1, 0])
        axes[1, 0].set_title('Priority 1 Statistical Metrics', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylim(0, 1.05)
        axes[1, 0].set_ylabel('Score (0.0 to 1.0)', fontweight='bold')
        axes[1, 0].set_xlabel('Optimisation Phase', fontweight='bold')
        for p in axes[1, 0].patches:
            axes[1, 0].annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='center', xytext=(0, 9), textcoords='offset points', fontweight='bold')

        # 4. Bottom Right: Financial Utility (HER)
        # Translates True Positives into capital preservation and False Positives into frictional drag.
        def calculate_her_from_cm(cm):
            tp = cm[0][0]
            fp = cm[1][0] + cm[2][0]
            mitigated_loss = tp * 0.062
            hedging_cost = fp * ((0.005 * 1.4) + 0.002)
            if hedging_cost > 0: return mitigated_loss / hedging_cost
            return 0.0

        her_vals = [calculate_her_from_cm(base_cm), calculate_her_from_cm(apex_cm)]
        sns.barplot(x=['Baseline', 'V3 Apex'], y=her_vals, palette=['#e74c3c', '#27ae60'], ax=axes[1, 1])
        axes[1, 1].set_title('Hedging Efficiency Ratio (HER)', fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel('Capital Preservation Multiplier (x)', fontweight='bold')
        for p in axes[1, 1].patches:
            val = p.get_height()
            axes[1, 1].annotate(f"{val:.2f}x", (p.get_x() + p.get_width() / 2., val), 
                        ha='center', va='bottom', xytext=(0, 5), textcoords='offset points', fontweight='bold', fontsize=11)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plot_name = f'{company_name}_Unified_Dashboard.png'.replace(" ", "_")
        plt.savefig(plot_name, dpi=300)
        plt.close('all')
        print(f"      {Colors.GREEN}[SUCCESS] Saved Unified Output: {plot_name}{Colors.ENDC}")
        
        # --- PLOT 1: CONFUSION MATRIX HEATMAPS ---
        # Individual output generation for granular report inclusion.
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f'Optimisation Impact: {company_name} ({model_target})', fontsize=16, fontweight='bold')
        
        labels = ['P1 (Critical)', 'P2 (Urgent)', 'P3 (Routine)']
        
        # Baseline Plot
        sns.heatmap(base_cm, annot=True, fmt='d', cmap='Reds', ax=axes[0], xticklabels=labels, yticklabels=labels, cbar=False)
        axes[0].set_title('Baseline (50% Threshold)\nHigh False Positives', fontsize=12)
        axes[0].set_ylabel('Actual Market State', fontweight='bold')
        axes[0].set_xlabel('Predicted Market State', fontweight='bold')
        
        # Apex Plot
        sns.heatmap(apex_cm, annot=True, fmt='d', cmap='Blues', ax=axes[1], xticklabels=labels, yticklabels=labels, cbar=False)
        axes[1].set_title('V3 Apex (65% Threshold & Pruned Features)\nHigh Precision / Filtered Noise', fontsize=12)
        axes[1].set_xlabel('Predicted Market State', fontweight='bold')
        
        plt.tight_layout()
        plot1_name = f'{company_name}_Confusion_Comparison.png'.replace(" ", "_")
        plt.savefig(plot1_name, dpi=300)
        
        # --- PLOT 2: PRECISION VS RECALL BAR CHART ---
        def extract_p1(report):
            if '1' in report: return report['1']['precision'], report['1']['recall']
            elif '1.0' in report: return report['1.0']['precision'], report['1.0']['recall']
            else: return 0.0, 0.0

        b_prec, b_rec = extract_p1(base_report)
        a_prec, a_rec = extract_p1(apex_report)
        
        metrics_df = pd.DataFrame({
            'Mode': ['Baseline', 'Baseline', 'V3 Apex', 'V3 Apex'],
            'Metric': ['Precision (Trust)', 'Recall (Capture)', 'Precision (Trust)', 'Recall (Capture)'],
            'Score': [b_prec, b_rec, a_prec, a_rec]
        })
        
        plt.figure(figsize=(8, 6))
        ax = sns.barplot(x='Mode', y='Score', hue='Metric', data=metrics_df, palette=['#e74c3c', '#3498db'])
        plt.title(f'Priority 1 Triage Metrics: {company_name}', fontsize=14, fontweight='bold')
        plt.ylim(0, 1.05)
        plt.ylabel('Score (0.0 to 1.0)', fontweight='bold')
        plt.xlabel('Optimisation Phase', fontweight='bold')
        
        # Add data labels
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='center', xytext=(0, 9), textcoords='offset points', fontweight='bold')
                        
        plt.tight_layout()
        plot2_name = f'{company_name}_Metrics_Bar.png'.replace(" ", "_")
        plt.savefig(plot2_name, dpi=300)
        plt.close('all')
        
       # --- PLOT 3: FINANCIAL UTILITY (HER) ---
        def calculate_her_from_cm(cm):
            tp = cm[0][0] # True Positives (Top Left)
            fp = cm[1][0] + cm[2][0] # False Positives (Sum of Column 1, excluding TP)
            
            # Institutional Constants
            avg_p1_shortfall = 0.062
            base_put_premium = 0.005
            vol_expansion_penalty = 1.4
            execution_slippage = 0.002
            
            mitigated_loss = tp * avg_p1_shortfall
            hedging_cost = fp * ((base_put_premium * vol_expansion_penalty) + execution_slippage)
            
            if hedging_cost > 0:
                return mitigated_loss / hedging_cost
            return 0.0 # Standardize to 0.0 if no True Positives or False Positives

        # Calculate dynamic HER for both modes using the extracted confusion matrices
        base_her = calculate_her_from_cm(base_cm)
        apex_her = calculate_her_from_cm(apex_cm)
        her_vals = [base_her, apex_her]

        plt.figure(figsize=(6, 4))
        ax = sns.barplot(x=['Baseline', 'V3 Apex'], y=her_vals, palette=['#e74c3c', '#27ae60'])
        plt.title(f'Hedging Efficiency Ratio (HER): {company_name}', fontsize=14, fontweight='bold')
        plt.ylabel('Capital Preservation Multiplier (x)', fontweight='bold')
        
        # Inject the data labels dynamically onto the bars
        for p in ax.patches:
            val = p.get_height()
            ax.annotate(f"{val:.2f}x", (p.get_x() + p.get_width() / 2., val), 
                        ha='center', va='bottom', xytext=(0, 5), textcoords='offset points', fontweight='bold', fontsize=11)
                        
        plt.tight_layout()
        plot3_name = f'{company_name}_HER_Chart.png'.replace(" ", "_")
        plt.savefig(plot3_name, dpi=300)
        print(f"      {Colors.GREEN}[SUCCESS] Saved: {plot1_name} and {plot2_name}{Colors.ENDC}")

# --- LAYER 3: EVALUATION ENGINE & ABLATION FRAMEWORK ---
# Executes the core architectural ablation study. Prompts user for target asset
# and optimization phase. Routes the tensor through the chosen methodological boundary.

def execute_triage_evaluation(df: pd.DataFrame, triage_engine: FinancialTriageClassifier):
    """
    Command-line orchestrator for executing inference via the FinancialTriageClassifier.
    Parses user routing requests and formats multi-class outputs for non-technical stakeholders.
    """
    # --- ASSET SELECTION ---
    print("\nSelect Asset for Evaluation:")
    keys = list(TARGET_SECTOR.keys())
    for i, key in enumerate(keys): 
        print(f"   {Colors.CYAN}[{i+1}]{Colors.ENDC} {key}")
    print(f"   {Colors.CYAN}[{len(keys)+1}]{Colors.ENDC} ALL ASSETS (Batch Evaluate)")
    
    try: 
        selection = int(input(f"\n{Colors.BOLD}Selection: {Colors.ENDC}"))
        if selection == len(keys) + 1: 
            targets = keys
        else:
            targets = [keys[selection - 1]]
    except:
        print(f"{Colors.FAIL}Invalid input.{Colors.ENDC}")
        return

    # --- OPTIMISATION MODE SELECTION ---
    print("\nSelect Optimisation Phase (Algorithmic Transformation):")
    print(f"   {Colors.CYAN}[1]{Colors.ENDC} BASELINE: Default parameters. High noise, frequent False Positives.")
    print(f"   {Colors.CYAN}[2]{Colors.ENDC} V1 CALIBRATION: Lowers the P1 risk boundary to capture >3.0% volatility shocks.")
    print(f"   {Colors.CYAN}[3]{Colors.ENDC} V2 DIMENSIONAL REDUCTION: Drops redundant noise, relying only on 5 core anchor variables.")
    print(f"   {Colors.CYAN}[4]{Colors.ENDC} V3 APEX ENGINE: Enforces a strict 65% probability threshold to mathematically suppress False Positives.")
    print(f"   {Colors.GREEN}[5]{Colors.ENDC} GENERATE VISUAL REPORT (Saves Side-by-Side Plots to Disk)")
    
    try: 
        mode_sel = int(input(f"\n{Colors.BOLD}Selection: {Colors.ENDC}"))
    except:
        print(f"{Colors.WARNING}Invalid input. Defaulting to Baseline.{Colors.ENDC}")
        mode_sel = 1

    if mode_sel == 5:
        generate_comparative_visuals(df, triage_engine, targets)
        return

    mode_map = {1: "baseline", 2: "v1_target", 3: "v2_dim_red", 4: "v3_apex"}
    active_mode = mode_map.get(mode_sel, "baseline")
    print(f"\n{Colors.WARNING}> INFO: Executing Classification Inference in [{active_mode.upper()}] Mode...{Colors.ENDC}")
    
    for company in targets:
        print(f"\n{Colors.HEADER}=========================================================={Colors.ENDC}")
        print(f"   {Colors.BOLD}TARGET ASSET: {company.upper()}{Colors.ENDC}")
        print(f"{Colors.HEADER}=========================================================={Colors.ENDC}")
        
        results = triage_engine.evaluate_triage(df, company, optimization_mode=active_mode)
        
        if not results:
            print(f"   {Colors.FAIL}[WARN] Insufficient data for {company}. Skipping.{Colors.ENDC}")
            continue
            
        for model_name, metrics in results.items():
            print(f"\n{Colors.BLUE}--- MODEL: {model_name} ---{Colors.ENDC}")
    
            cm = metrics['Confusion_Matrix']
            print(f"\n{Colors.BOLD}Discrete Risk Classification Matrix:{Colors.ENDC}")
            print(f"   {Colors.WARNING}* Row = Historical Reality (Did the asset actually crash?){Colors.ENDC}")
            print(f"   {Colors.WARNING}* Col = Algorithmic Prediction (Did the system trigger a hedge?){Colors.ENDC}")
            print("\n                [PREDICTED STATE]")
            print(f"            {Colors.FAIL}P1(Red){Colors.ENDC}   {Colors.WARNING}P2(Yel){Colors.ENDC}   {Colors.GREEN}P3(Grn){Colors.ENDC}")
            print(f"    {Colors.FAIL}P1(Red){Colors.ENDC}   {cm[0][0]:<7}   {cm[0][1]:<7}   {cm[0][2]:<7}")
            print(f"ACT {Colors.WARNING}P2(Yel){Colors.ENDC}   {cm[1][0]:<7}   {cm[1][1]:<7}   {cm[1][2]:<7}")
            print(f"    {Colors.GREEN}P3(Grn){Colors.ENDC}   {cm[2][0]:<7}   {cm[2][1]:<7}   {cm[2][2]:<7}")
            
            report = metrics['Classification_Report']
            try:
                p1_metrics = report['1']
                print(f"\n{Colors.BOLD}Priority 1 (Critical Risk) Fiduciary Output:{Colors.ENDC}")
                
                prec_color = Colors.GREEN if p1_metrics['precision'] > 0.5 else Colors.FAIL
                rec_color = Colors.GREEN if p1_metrics['recall'] > 0.5 else Colors.FAIL
                f1_color = Colors.GREEN if p1_metrics['f1-score'] > 0.5 else Colors.FAIL
                
                print(f"  Precision (Trust):  {prec_color}{p1_metrics['precision']:.2f}{Colors.ENDC} (Probability the alert represents a real crash)")
                print(f"  Recall (Capture):   {rec_color}{p1_metrics['recall']:.2f}{Colors.ENDC} (Percentage of historical Black Swans successfully hedged)")
                print(f"  F1-Score:           {f1_color}{p1_metrics['f1-score']:.2f}{Colors.ENDC}")

                # --- DYNAMIC HER (HEDGING EFFICIENCY RATIO) TRANSLATION PATCH ---
                tp = cm[0][0]
                fp = cm[1][0] + cm[2][0]
                
                avg_p1_shortfall = 0.062
                base_put_premium = 0.005
                vol_expansion_penalty = 1.4
                execution_slippage = 0.002
                
                mitigated_loss = tp * avg_p1_shortfall
                hedging_cost = fp * ((base_put_premium * vol_expansion_penalty) + execution_slippage)
                
                if hedging_cost > 0:
                    her = mitigated_loss / hedging_cost
                else:
                    her = float('inf') if tp > 0 else 0.0
                    
                print(f"  Hedging Efficiency: {Colors.BLUE}{her:.2f}x{Colors.ENDC} (Ratio of Capital Preserved against Frictional Drag)")

            except KeyError:
                print(f"\n  {Colors.WARNING}[No Priority 1 events occurred in the test window for this asset]{Colors.ENDC}")
                
# --- MAIN APPLICATION LOGIC ---
# The primary execution loop. Handles data ingestion, matrix mounting, 
# initialization of the classification architectures, and continuous user routing.

def main():
    print_header("COM5001: ALGORITHMIC TRIAGE EVALUATION SUITE // SYSTEM BOOT")
    print(f"\n{Colors.CYAN}> INFO: Loading 16-Dimensional Matrix from ./{STORAGE_PATH}...{Colors.ENDC}")
    
    try:
        df = get_clean_data(
            tickers=TARGET_SECTOR, 
            start_date='2015-01-01', 
            end_date=pd.Timestamp.now().strftime('%Y-%m-%d'), 
            storage_dir=STORAGE_PATH
        )
        print(f" {Colors.GREEN}> SUCCESS: Historical Memory Loaded.{Colors.ENDC}")
    except Exception as e:
        print(f"{Colors.FAIL}CRITICAL ERROR loading data: {e}{Colors.ENDC}")
        sys.exit(1)

    print(f"{Colors.CYAN}> INFO: Initialising Triage Classifiers...{Colors.ENDC}")
    triage_engine = FinancialTriageClassifier(storage_dir=STORAGE_PATH)

    while True:
        print_header("EVALUATION HUB")
        print(f"   {Colors.CYAN}[1]{Colors.ENDC} Execute Triage Classification Evaluation")
        print(f"   {Colors.CYAN}[2]{Colors.ENDC} Shutdown")
        print("-" * 60)
        
        try: choice = input(f"{Colors.BOLD}Select Command: {Colors.ENDC}")
        except KeyboardInterrupt:
            print("\nForce Shutdown Initiated.")
            sys.exit()

        if choice == '1': 
            execute_triage_evaluation(df, triage_engine)
            wait_for_user()
        elif choice == '2':
            print("System Shutdown.")
            sys.exit()
        else:
            print(f"{Colors.FAIL}Invalid Command.{Colors.ENDC}")

if __name__ == "__main__":
    main()