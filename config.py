from dataclasses import dataclass
from datetime import date
import numpy as np
import glob
import os

# --- TIME SETTINGS ---
TRADING_DAYS_PER_YEAR = 252

def get_trading_steps(start_date, end_date):
    # Calculate business days between dates
    return np.busday_count(start_date, end_date)

def get_most_recent_options_file(data_dir="data"):
    files = glob.glob(os.path.join(data_dir, "options_data_*.csv"))
    if not files:
        raise FileNotFoundError(f"No options data files found in {data_dir}")
    return max(files, key=os.path.getctime)

@dataclass
class Regime:
    """Defines the Market View"""
    name: str
    drift: float
    volatility: float
    risk_free_rate: float = 0.04
    start_price: float = 0.0  # To be set from data
    n_paths: int = 1000
    n_steps: int = 0 # To be set after date loading

@dataclass
class StrategyConstraints:
    """Defines Execution Rules"""
    min_debit: float = 0.20
    max_debit: float = 0.70
    min_width: float = 1.00
    max_width: float = 5.00
    slippage_per_leg: float = 0.02
    take_profit_pct: float = 0.80
    stop_loss_val: float = 0.10

@dataclass
class Experiment:
    symbol: str
    regime: Regime
    constraints: StrategyConstraints
    
    # Set these later based on data
    sim_start_date: date = None
    expiration_date: date = date(2027, 1, 15) # Default or can be parameter