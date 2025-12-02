import pandas as pd
import numpy as np

class ChainLoader:
    def __init__(self, csv_path):
        self.csv_path = csv_path

    def load_and_filter(self, target_symbol="ETHA", target_expiry="2027-01-15"):
        """
        Ingests Raw CSV and returns cleaned calls for the target chain.
        """
        print(f"Loading {self.csv_path}...")
        
        # CHANGED: We now load 'option_price' instead of bid/ask
        # We also need 'date' to extract simulation start date
        cols = ['symbol', 'date', 'expiration', 'option_type', 'strike', 'option_price', 'underlying_price', 'iv']
        
        df = pd.read_csv(self.csv_path, usecols=cols)
        
        # 1. Filter Logic
        mask = (
            (df['symbol'] == target_symbol) & 
            (df['expiration'] == target_expiry) & 
            (df['option_type'] == 'C')
        )
        chain = df[mask].copy()
        
        if chain.empty:
            raise ValueError(f"No data found for {target_symbol} expiring {target_expiry}")

        # Sort by strike for combinatorics
        chain = chain.sort_values('strike').reset_index(drop=True)
        
        # Update Global Config with actual Spot Price from Data
        current_spot = chain['underlying_price'].iloc[0]
        
        return chain, current_spot

    def generate_spread_universe(self, chain_df, constraints):
        """
        Generates DF_SPREADS (The Menu) using 'option_price'
        """
        spreads = []
        
        strikes = chain_df['strike'].values
        # CHANGED: Use the single price column
        prices = chain_df['option_price'].values 
        
        # Loop through all combinations
        for i in range(len(strikes)):
            for j in range(i + 1, len(strikes)):
                k_long = strikes[i]
                k_short = strikes[j]
                width = k_short - k_long
                
                # Global Width Constraint
                if not (constraints.min_width <= width <= constraints.max_width):
                    continue
                
                # CHANGED: Cost Calculation
                # We assume we fill at 'option_price' +/- fixed slippage
                # Long Leg: Price + 0.02
                # Short Leg: Price - 0.02
                cost_long = prices[i] + constraints.slippage_per_leg
                credit_short = prices[j] - constraints.slippage_per_leg
                debit = cost_long - credit_short
                
                # Global Price Constraint ($0.20 - $0.70)
                if not (constraints.min_debit <= debit <= constraints.max_debit):
                    continue
                
                spreads.append({
                    'long_k': k_long,
                    'short_k': k_short,
                    'width': round(width, 2),
                    'debit': round(debit, 2),
                    'max_profit': round(width - debit, 2),
                    # Define Targets immediately based on width
                    'profit_target': round(width * constraints.take_profit_pct, 2),
                    'stop_loss': constraints.stop_loss_val
                })
                
        return pd.DataFrame(spreads)

if __name__ == "__main__":
    csv_path = "data/options_data_2025-12-01.csv"
    loader = ChainLoader(csv_path)
    chain, spot = loader.load_and_filter()
    print(chain)
    print(spot)
    menu = loader.generate_spread_universe(chain)
    print(menu)
    