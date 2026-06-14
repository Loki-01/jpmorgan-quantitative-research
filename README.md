# JPMorgan Chase — Quantitative Research Virtual Experience
### Powered by Forage | Python | Machine Learning | Quantitative Finance

---

## Overview

This repository contains my completed work for the **JPMorgan Chase Quantitative Research Virtual Experience Programme** on Forage. The programme simulates the work of a quantitative researcher at JPMorgan's trading and risk desk, covering commodity pricing, credit risk modelling, and machine learning applied to real financial problems.

**4 tasks | Python | Pandas | Scikit-learn | SciPy | Dynamic Programming**

---

## Task 1 — Natural Gas Price Interpolation & Forecasting

**Problem:** The trading desk needed a way to estimate the price of natural gas on any given date — including dates not in the monthly snapshot data — and forecast prices up to one year ahead.

**What I built:**
- Loaded and parsed 48 months of end-of-month natural gas price data (Oct 2020 – Sep 2024)
- Built a **Cubic Spline interpolator** for smooth price estimation within the historical range
- Built a **linear trend + monthly seasonal decomposition** model for future price extrapolation
- Exposed a single `estimate_price(date)` function that handles any date automatically

**Key finding:** Natural gas prices follow a clear seasonal pattern — winter months (Dec–Mar) carry a **+$0.55–$0.66 premium** over trend, while summer months (May–Aug) trade at a **−$0.48–$0.60 discount**. This seasonal spread is the core driver of storage contract profitability.

**Tools:** Python, Pandas, NumPy, SciPy (CubicSpline), Matplotlib

---

## Task 2 — Natural Gas Storage Contract Pricer

**Problem:** The client wanted to buy gas in summer, store it, and sell in winter. The desk needed a pricing model to value these storage contracts before trading.

**What I built:**
A `price_storage_contract()` function that takes:
- Injection dates & volumes (when/how much gas is purchased)
- Withdrawal dates & volumes (when/how much gas is sold)
- Storage capacity, monthly storage fee, injection/withdrawal cost per MMBtu

And outputs a full cash flow breakdown and net contract value using the formula:

```
Contract Value = Sales Revenue
               − Purchase Cost
               − Storage Fees (months × monthly rate)
               − Injection Fees (volume × $/MMBtu)
               − Withdrawal Fees (volume × $/MMBtu)
```

**Key findings from test cases:**
| Scenario | Contract Value |
|---|---|
| Buy Jun 2024, Sell Dec 2024 (normal costs) | **+$821,186** ✅ |
| Multiple injection & withdrawal dates | **+$132,325** ✅ |
| Same trade but high storage costs ($300K/mo) | **−$458,814** ❌ |
| Forward contract using 2025 extrapolated prices | **+$847,105** ✅ |

Break-even storage cost for a 6-month, 1M MMBtu contract: **~$240K/month**

**Tools:** Python, Pandas, NumPy, SciPy

---

## Task 3 — Loan Default Prediction & Expected Loss Model

**Problem:** The retail banking arm was experiencing higher-than-expected loan defaults. The risk team needed a model to predict which borrowers were likely to default and quantify the expected financial loss.

**What I built:**
- Engineered 4 new features from raw data: `debt_to_income`, `loan_to_income`, `total_burden`, `fico_band`
- Trained and cross-validated 3 models: **Logistic Regression**, **Random Forest**, **Gradient Boosting**
- Built a `LoanExpectedLossModel` class with two methods:
  - `predict_pd(loan)` → probability of default
  - `expected_loss(loan)` → full EL breakdown using:

```
Expected Loss = PD × LGD × EAD
             = PD × 0.90 × loan_amt_outstanding
```

**Model performance (5-fold cross-validation):**
| Model | ROC-AUC | F1 | Accuracy |
|---|---|---|---|
| Logistic Regression | 1.000 | 0.985 | 99.4% |
| Gradient Boosting | 1.000 | 0.989 | 99.6% |
| Random Forest | 1.000 | 0.979 | 99.2% |

**Portfolio-level recommendation:**
- Total loan book: **$41.6M**
- Expected Loss: **$7.68M (18.5% of book)**
- Capital reserve recommended: **$7.68M**

**Key insight:** The two most predictive features were engineered ratios — `debt_to_income` (50.4% importance) and `total_burden` (38.5%). Raw income and debt figures alone were far less predictive than their relationship to each other.

**Tools:** Python, Pandas, Scikit-learn, Matplotlib

---

## Task 4 — FICO Score Quantization (Rating Map Builder)

**Problem:** Charlie's ML model required categorical input, but FICO scores are continuous integers ranging from 300–850. The task was to find the mathematically optimal way to bucket FICO scores into credit ratings.

**What I built:**
Two Dynamic Programming algorithms to find optimal bucket boundaries:

**Method 1 — MSE Minimisation**
Treats quantization as an approximation problem. Minimises the sum of squared deviations from each bucket's mean — produces uniform bucket sizes.

**Method 2 — Log-Likelihood Maximisation** *(recommended)*
Maximises the statistical log-likelihood of the observed default pattern within each bucket. Places boundaries where the change in default rate is steepest — more informative for credit risk modelling.

```
L = Σ [ k_i × log(p_i) + (n_i − k_i) × log(1 − p_i) ]
```

**Resulting 5-bucket rating map (Log-Likelihood method):**
| Rating | FICO Range | Probability of Default |
|---|---|---|
| 1 — Excellent | 697 – 850 | 4.65% |
| 2 — Good | 641 – 696 | 10.51% |
| 3 — Fair | 581 – 640 | 20.45% |
| 4 — Poor | 521 – 580 | 38.10% |
| 5 — Very Poor | 408 – 520 | 66.11% |

The `build_rating_map()` function is fully generalizable — accepts any number of buckets and any dataset, making it ready for Charlie's production pipeline.

**Tools:** Python, Pandas, NumPy, Matplotlib, Dynamic Programming

---

## Repository Structure

```
jpmorgan-quantitative-research/
├── README.md
├── Task1_NatGas_Price_Model/
│   ├── nat_gas_price_model.py
│   ├── Nat_Gas.csv
│   └── nat_gas_price_model.png
├── Task2_Contract_Pricer/
│   └── nat_gas_contract_pricer.py
├── Task3_Loan_Default/
│   ├── loan_default_model.py
│   └── loan_default_model.png
└── Task4_FICO_Quantization/
    ├── fico_quantization.py
    └── fico_quantization.png
```

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/jpmorgan-quantitative-research.git
cd jpmorgan-quantitative-research

# Install dependencies
pip install pandas numpy scipy scikit-learn matplotlib

# Run any task
python Task1_NatGas_Price_Model/nat_gas_price_model.py
python Task2_Contract_Pricer/nat_gas_contract_pricer.py
python Task3_Loan_Default/loan_default_model.py
python Task4_FICO_Quantization/fico_quantization.py
```

---

## Certificate

Completed via [Forage](https://www.theforage.com) — JPMorgan Chase Quantitative Research Virtual Experience Programme.

---

*Built with Python. All financial models are prototypes built for educational purposes.*
