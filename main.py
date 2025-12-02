from config import Experiment, Regime, StrategyConstraints, get_trading_steps, get_most_recent_options_file
from data_loader import ChainLoader
from valuation_engine import ValuationEngine
from alpha_scanner import AlphaScanner
import pandas as pd
import os
from datetime import datetime, date
import json
import numpy as np
from dataclasses import asdict

def save_experiment_metadata(experiment, output_dir):
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (datetime, date)):
                return obj.isoformat()
            return super(NumpyEncoder, self).default(obj)

    metadata = {
        "symbol": experiment.symbol,
        "regime": asdict(experiment.regime),
        "constraints": asdict(experiment.constraints),
        "simulation_settings": {
            "start_date": str(experiment.sim_start_date),
            "expiration_date": str(experiment.expiration_date),
            "csv_source": get_most_recent_options_file()
        }
    }
    
    metadata_path = os.path.join(output_dir, "experiment_config.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4, cls=NumpyEncoder)
    print(f"Experiment metadata saved to '{metadata_path}'")

def setup_experiment(symbol: str, regime_name="Moderate Bull"):
    # 1. Find Data
    # For now, we just take the most recent one as we don't have a symbol mapping yet
    # In a real system, we'd look up "data/options_{symbol}_..."
    options_csv = get_most_recent_options_file()
    
    # Check if the requested symbol exists in the file
    # We read the entire 'symbol' column to be safe, or just assume the user knows the file content
    # Reading unique symbols from the CSV to verify availability
    try:
        df_symbols = pd.read_csv(options_csv, usecols=['symbol'])
        available_symbols = df_symbols['symbol'].unique()
        
        if symbol not in available_symbols:
            print(f"Warning: Requested {symbol} not found in {options_csv}. Available: {available_symbols}")
            # Fallback logic or error raising? 
            # For now, we will trust the user intent if they want to proceed, or pick the first available if strictly needed.
            # But let's stick to the user's requested symbol so the error bubbles up from loader if missing.
        else:
            print(f"Found {symbol} in {options_csv}")

    except Exception as e:
        print(f"Error checking symbols in CSV: {e}")

    # 2. Create Experiment
    regime = Regime(
        name=regime_name,
        drift=0.15,
        volatility=0.60, # Default higher vol for Crypto/ETHA
        start_price=0.0 # Will update after full load
    )
    
    # Adjust constraints based on symbol if needed
    if symbol == "AAPL":
         constraints = StrategyConstraints(
            min_debit=2.0,
            max_debit=8.0,
            min_width=5.0,
            max_width=25.0,
            take_profit_pct=0.50, 
            stop_loss_val=0.50
        )
         regime.volatility = 0.30
    else:
        # Default Constraints (likely for lower priced assets like ETHA ~$20)
        constraints = StrategyConstraints(
            min_debit=0.20,
            max_debit=2.00, # Adjusted for lower price
            min_width=1.00,
            max_width=5.00,
            take_profit_pct=0.80,
            stop_loss_val=0.10
        )
    
    experiment = Experiment(
        symbol=symbol,
        regime=regime,
        constraints=constraints,
        expiration_date=date(2027, 1, 15)
    )
    
    return experiment, options_csv

def main():
    # User Intent: Run for specific symbol
    target_symbol = "IBIT" # Could be CLI arg
    
    experiment, csv_path = setup_experiment(target_symbol)
    
    print(f"=== STARTING ALPHA SCANNER FOR {experiment.symbol} ===")
    print(f"Regime: {experiment.regime.name}")
    
    # 1. Load Data
    loader = ChainLoader(csv_path)
    try:
        # Pass explicit expiry from experiment
        chain, spot = loader.load_and_filter(
            target_symbol=experiment.symbol, 
            target_expiry=str(experiment.expiration_date)
        )
        
        # Update Experiment with Data
        experiment.regime.start_price = spot
        
        # Get date from first row of chain
        date_str = chain['date'].iloc[0]
        experiment.sim_start_date = datetime.strptime(date_str, '%Y-%m-%d').date()
        
        # Update n_steps
        experiment.regime.n_steps = get_trading_steps(experiment.sim_start_date, experiment.expiration_date)
        
        print(f"Data Loaded. Spot: ${spot:.2f} | Start Date: {experiment.sim_start_date}")
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Generate Menu
    # Pass constraints explicitly
    menu = loader.generate_spread_universe(chain, experiment.constraints)
    print(f"Generated {len(menu)} spread candidates after filtering.")
    
    # 3. Pre-Calculate Valuation Surface
    unique_strikes = pd.concat([menu['long_k'], menu['short_k']]).unique()
    p_min = spot * 0.5
    p_max = spot * 2.5
    
    surface = ValuationEngine.build_lookup_surface(
        unique_strikes, experiment.regime, p_min, p_max
    )
    
    # 4. Run Vectorized Simulation
    # Pass Experiment
    engine = AlphaScanner(experiment)
    report = engine.run_scan(menu, surface)
    
    # 5. Output Report
    print("\n=== TOP 10 STRATEGIES (Sorted by Sharpe) ===")
    print(report.head(10).to_string(index=False))
    
    # Create Output Directory
    output_dir = f"results/{experiment.symbol}_{experiment.regime.name.replace(' ', '_')}_{experiment.sim_start_date}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save Metadata
    save_experiment_metadata(experiment, output_dir)
    
    output_path = os.path.join(output_dir, "alpha_report.csv")
    report.to_csv(output_path, index=False)
    print(f"\nFull report saved to '{output_path}'")

if __name__ == "__main__":
    main()