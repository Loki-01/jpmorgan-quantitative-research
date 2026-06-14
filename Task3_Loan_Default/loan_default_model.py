"""
Loan Default Probability & Expected Loss Model
================================================
JPMorgan Chase – Quantitative Research Virtual Experience
Task 3: Predict probability of default (PD) and compute expected loss (EL).

Formula:
    Expected Loss = PD × LGD × EAD
    where:
        PD  = Probability of Default (from our model)
        LGD = Loss Given Default = 1 - Recovery Rate = 1 - 0.10 = 0.90
        EAD = Exposure at Default = loan_amt_outstanding

Usage:
    python loan_default_model.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, roc_curve, brier_score_loss,
                              classification_report)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════════════════════
# 1.  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

RECOVERY_RATE = 0.10          # 10% recovery as specified
LGD           = 1 - RECOVERY_RATE   # Loss Given Default = 90%
RANDOM_STATE  = 42


# ══════════════════════════════════════════════════════════════════════════════
# 2.  LOAD & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def load_and_prepare(path: str):
    df = pd.read_csv(path)

    # ── Derived features ──
    # Debt-to-income ratio: how leveraged is the borrower?
    df['debt_to_income']     = df['total_debt_outstanding'] / (df['income'] + 1)

    # Loan-to-income ratio: size of this specific loan relative to earnings
    df['loan_to_income']     = df['loan_amt_outstanding']   / (df['income'] + 1)

    # Total debt burden (loan + other debt) relative to income
    df['total_burden']       = (df['loan_amt_outstanding'] + df['total_debt_outstanding']) / (df['income'] + 1)

    # FICO band: coarse bucketing often captures nonlinearity better
    df['fico_band'] = pd.cut(df['fico_score'],
                             bins=[0, 580, 620, 660, 700, 740, 850],
                             labels=[1, 2, 3, 4, 5, 6]).astype(float)

    return df

FEATURES = [
    'credit_lines_outstanding',
    'loan_amt_outstanding',
    'total_debt_outstanding',
    'income',
    'years_employed',
    'fico_score',
    'debt_to_income',
    'loan_to_income',
    'total_burden',
    'fico_band',
]


# ══════════════════════════════════════════════════════════════════════════════
# 3.  MODELS
# ══════════════════════════════════════════════════════════════════════════════

MODELS = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('clf',    LogisticRegression(class_weight='balanced',
                                      max_iter=1000,
                                      random_state=RANDOM_STATE))
    ]),
    'Random Forest': RandomForestClassifier(
        n_estimators=200, max_depth=8,
        class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=RANDOM_STATE
    ),
}


# ══════════════════════════════════════════════════════════════════════════════
# 4.  CROSS-VALIDATION & MODEL SELECTION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_models(X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ['roc_auc', 'f1', 'accuracy', 'neg_brier_score']
    results = {}

    print("\n" + "═" * 60)
    print("  MODEL COMPARISON — 5-Fold Stratified Cross-Validation")
    print("═" * 60)

    for name, model in MODELS.items():
        cv_res = cross_validate(model, X, y, cv=cv, scoring=scoring)
        results[name] = {
            'ROC-AUC':     cv_res['test_roc_auc'].mean(),
            'F1':          cv_res['test_f1'].mean(),
            'Accuracy':    cv_res['test_accuracy'].mean(),
            'Brier Score': -cv_res['test_neg_brier_score'].mean(),
        }
        print(f"\n  {name}:")
        for k, v in results[name].items():
            print(f"    {k:<15}: {v:.4f}")

    # Pick best by ROC-AUC
    best_name = max(results, key=lambda k: results[k]['ROC-AUC'])
    print(f"\n  ✅ Best model: {best_name} "
          f"(ROC-AUC = {results[best_name]['ROC-AUC']:.4f})")
    print("═" * 60)

    return results, best_name


# ══════════════════════════════════════════════════════════════════════════════
# 5.  EXPECTED LOSS FUNCTION  ← the key deliverable
# ══════════════════════════════════════════════════════════════════════════════

class LoanExpectedLossModel:
    """
    Predict probability of default and compute expected loss for a loan.

    Parameters
    ----------
    model      : fitted sklearn classifier with predict_proba
    features   : list of feature names the model was trained on
    lgd        : Loss Given Default (default = 0.90, i.e. 10% recovery)
    """

    def __init__(self, model, features: list, lgd: float = LGD):
        self.model    = model
        self.features = features
        self.lgd      = lgd

    def predict_pd(self, loan: dict) -> float:
        """Return probability of default for a single loan (dict of features)."""
        row = self._prepare_row(loan)
        return float(self.model.predict_proba(row)[0, 1])

    def expected_loss(self, loan: dict) -> dict:
        """
        Compute expected loss for a loan.

        Parameters
        ----------
        loan : dict with keys matching FEATURES plus 'loan_amt_outstanding'

        Returns
        -------
        dict with PD, EAD, LGD, and Expected Loss
        """
        pd_val = self.predict_pd(loan)
        ead    = loan.get('loan_amt_outstanding', 0)
        el     = pd_val * self.lgd * ead

        return {
            'PD  (Probability of Default)':  round(pd_val, 6),
            'EAD (Exposure at Default, $)':  round(ead,    2),
            'LGD (Loss Given Default)':       round(self.lgd, 2),
            'Expected Loss ($)':              round(el,     2),
        }

    def _prepare_row(self, loan: dict) -> pd.DataFrame:
        """Engineer same features as training data from a raw loan dict."""
        d = dict(loan)
        inc  = d.get('income', 1) + 1
        d['debt_to_income'] = d.get('total_debt_outstanding', 0) / inc
        d['loan_to_income'] = d.get('loan_amt_outstanding',   0) / inc
        d['total_burden']   = (d.get('loan_amt_outstanding', 0) +
                               d.get('total_debt_outstanding', 0)) / inc
        fico = d.get('fico_score', 638)
        d['fico_band'] = (1 if fico < 580 else 2 if fico < 620 else
                          3 if fico < 660 else 4 if fico < 700 else
                          5 if fico < 740 else 6)
        return pd.DataFrame([{f: d.get(f, 0) for f in self.features}])


# ══════════════════════════════════════════════════════════════════════════════
# 6.  VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_results(df, X, y, fitted_models, cv_results, best_name):
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Loan Default Model — JPMorgan Chase QR',
                 fontsize=15, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    COLORS = {'Logistic Regression': '#1f77b4',
              'Random Forest':       '#d62728',
              'Gradient Boosting':   '#2ca02c'}

    # ── Plot 1: ROC curves ──
    ax1 = fig.add_subplot(gs[0, 0:2])
    for name, model in fitted_models.items():
        proba = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, proba)
        auc = roc_auc_score(y, proba)
        ax1.plot(fpr, tpr, lw=2, color=COLORS[name],
                 label=f'{name}  (AUC = {auc:.3f})')
    ax1.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax1.set_xlabel('False Positive Rate', fontsize=10)
    ax1.set_ylabel('True Positive Rate',  fontsize=10)
    ax1.set_title('ROC Curves — All Models', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # ── Plot 2: Model comparison bar chart ──
    ax2 = fig.add_subplot(gs[0, 2])
    metrics = ['ROC-AUC', 'F1', 'Accuracy']
    x = np.arange(len(metrics))
    w = 0.25
    for i, (name, res) in enumerate(cv_results.items()):
        vals = [res[m] for m in metrics]
        ax2.bar(x + i*w, vals, w, label=name, color=list(COLORS.values())[i],
                edgecolor='white')
    ax2.set_xticks(x + w)
    ax2.set_xticklabels(metrics, fontsize=9)
    ax2.set_ylim(0, 1.05)
    ax2.set_title('CV Metric Comparison', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3, axis='y')

    # ── Plot 3: Feature importance (best model) ──
    ax3 = fig.add_subplot(gs[1, 0:2])
    best_model = fitted_models[best_name]
    if hasattr(best_model, 'feature_importances_'):
        imp = pd.Series(best_model.feature_importances_, index=FEATURES).sort_values()
        colors_fi = ['#d62728' if v >= imp.quantile(0.75) else
                     '#1f77b4' if v >= imp.quantile(0.5) else '#aec7e8'
                     for v in imp.values]
        bars = ax3.barh(imp.index, imp.values, color=colors_fi, edgecolor='white')
        for bar, val in zip(bars, imp.values):
            ax3.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                     f'{val:.3f}', va='center', fontsize=8)
        ax3.set_title(f'Feature Importance — {best_name}',
                      fontsize=11, fontweight='bold')
        ax3.set_xlabel('Importance Score')
        ax3.grid(True, alpha=0.3, axis='x')

    # ── Plot 4: PD distribution by default status ──
    ax4 = fig.add_subplot(gs[1, 2])
    best_model = fitted_models[best_name]
    proba = best_model.predict_proba(X)[:, 1]
    ax4.hist(proba[y == 0], bins=40, alpha=0.6, color='steelblue',
             label='No Default', density=True)
    ax4.hist(proba[y == 1], bins=40, alpha=0.6, color='#d62728',
             label='Default',    density=True)
    ax4.set_xlabel('Predicted PD', fontsize=10)
    ax4.set_ylabel('Density',      fontsize=10)
    ax4.set_title('PD Distribution by Default Status',
                  fontsize=11, fontweight='bold')
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)

    plt.savefig('loan_default_model.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Chart saved → loan_default_model.png")


# ══════════════════════════════════════════════════════════════════════════════
# 7.  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    # ── Load data ──
    df = load_and_prepare('Task_3_and_4_Loan_Data.csv')
    X  = df[FEATURES].values
    y  = df['default'].values

    print(f"\n  Dataset: {len(df):,} loans | Default rate: {y.mean():.1%}")
    print(f"  Features: {FEATURES}")

    # ── Cross-validate all models ──
    cv_results, best_name = evaluate_models(X, y)

    # ── Fit all models on full data for plots ──
    fitted_models = {}
    for name, model in MODELS.items():
        model.fit(X, y)
        fitted_models[name] = model

    # ── Generate visualisation ──
    plot_results(df, X, y, fitted_models, cv_results, best_name)

    # ── Build the expected loss model using the best model ──
    el_model = LoanExpectedLossModel(
        model    = fitted_models[best_name],
        features = FEATURES,
        lgd      = LGD,
    )

    # ── TEST CASES ──
    print("\n" + "═" * 60)
    print("  EXPECTED LOSS — TEST CASES")
    print(f"  Model: {best_name} | LGD: {LGD:.0%} | Recovery: {RECOVERY_RATE:.0%}")
    print("═" * 60)

    test_loans = [
        {
            'label': 'Low-Risk Borrower (high FICO, high income, low debt)',
            'loan':  {
                'credit_lines_outstanding': 0,
                'loan_amt_outstanding':     5000,
                'total_debt_outstanding':   2000,
                'income':                   90000,
                'years_employed':           8,
                'fico_score':               750,
            }
        },
        {
            'label': 'Medium-Risk Borrower (moderate FICO, moderate income)',
            'loan':  {
                'credit_lines_outstanding': 2,
                'loan_amt_outstanding':     8000,
                'total_debt_outstanding':   12000,
                'income':                   45000,
                'years_employed':           3,
                'fico_score':               620,
            }
        },
        {
            'label': 'High-Risk Borrower (low FICO, high debt, low income)',
            'loan':  {
                'credit_lines_outstanding': 5,
                'loan_amt_outstanding':     15000,
                'total_debt_outstanding':   25000,
                'income':                   28000,
                'years_employed':           1,
                'fico_score':               520,
            }
        },
        {
            'label': 'Real data example (customer 7442532 — known default)',
            'loan':  {
                'credit_lines_outstanding': 5,
                'loan_amt_outstanding':     1958.93,
                'total_debt_outstanding':   8228.75,
                'income':                   26648.44,
                'years_employed':           2,
                'fico_score':               572,
            }
        },
    ]

    for test in test_loans:
        print(f"\n  📋 {test['label']}")
        result = el_model.expected_loss(test['loan'])
        for k, v in result.items():
            print(f"     {k}: {v}")

    # ── Portfolio-level expected loss ──
    print("\n" + "═" * 60)
    print("  PORTFOLIO EXPECTED LOSS ESTIMATE")
    print("═" * 60)

    all_pd  = fitted_models[best_name].predict_proba(X)[:, 1]
    all_ead = df['loan_amt_outstanding'].values
    all_el  = all_pd * LGD * all_ead

    print(f"  Total loan book value  : ${all_ead.sum():>15,.2f}")
    print(f"  Total expected loss    : ${all_el.sum():>15,.2f}")
    print(f"  EL as % of book        : {all_el.sum()/all_ead.sum()*100:.2f}%")
    print(f"  Avg PD across portfolio: {all_pd.mean():.2%}")
    print(f"  Capital to reserve     : ${all_el.sum():>15,.2f}")
    print("═" * 60)
