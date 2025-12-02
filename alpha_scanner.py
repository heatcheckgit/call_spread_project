import numpy as np
import pandas as pd
from valuation_engine import ValuationEngine
from config import TRADING_DAYS_PER_YEAR
from data_loader import ChainLoader

class AlphaScanner:
    def __init__(self, experiment):
        self.regime = experiment.regime
        self.constraints = experiment.constraints

    def generate_paths(self):
        """Generates DF_PATHS using Trading Day drift"""
        # Consistent Time Step (1 Trading Day)
        dt = 1.0 / TRADING_DAYS_PER_YEAR
        
        drift = (self.regime.drift - 0.5 * self.regime.volatility ** 2) * dt
        vol = self.regime.volatility * np.sqrt(dt)
        
        # Z Matrix: (Steps, Paths)
        Z = np.random.normal(0, 1, (self.regime.n_steps, self.regime.n_paths))
        
        # Path Matrix initialization
        paths = np.zeros((self.regime.n_steps, self.regime.n_paths))
        paths[0] = self.regime.start_price
        
        # Run GBM
        for t in range(1, self.regime.n_steps):
            paths[t] = paths[t-1] * np.exp(drift + vol * Z[t])
            
        return paths

    def run_scan(self, df_spreads, lookup_surface):
        print(f"Scanning {len(df_spreads)} strategies against {self.regime.n_paths} paths...")
        
        paths = self.generate_paths()
        results = []
        
        for idx, row in df_spreads.iterrows():
            long_k = row['long_k']
            short_k = row['short_k']
            debit = row['debit']
            target = row['profit_target']
            stop = row['stop_loss']
            
            # Setup Arrays
            active_mask = np.ones(self.regime.n_paths, dtype=bool)
            final_pnl = np.zeros(self.regime.n_paths)
            days_held = np.full(self.regime.n_paths, self.regime.n_steps)
            stop_count = 0 # To calculate stop %
            
            # Loop through Trading Days
            for t in range(self.regime.n_steps):
                if not np.any(active_mask): break
                
                current_spots = paths[t]
                
                # O(1) Lookup (Direct Indexing)
                val_long = ValuationEngine.lookup_price(lookup_surface, long_k, current_spots, t)
                val_short = ValuationEngine.lookup_price(lookup_surface, short_k, current_spots, t)
                spread_values = val_long - val_short
                
                # Check Cashout
                win_mask = (spread_values >= target) & active_mask
                if np.any(win_mask):
                    final_pnl[win_mask] = target - debit
                    days_held[win_mask] = t
                    active_mask[win_mask] = False
                
                # Check Stop Loss
                loss_mask = (spread_values <= stop) & active_mask
                if np.any(loss_mask):
                    final_pnl[loss_mask] = stop - debit
                    days_held[loss_mask] = t
                    stop_count += np.sum(loss_mask)
                    active_mask[loss_mask] = False
            
            # Expiration
            if np.any(active_mask):
                final_spots = paths[-1, active_mask]
                exp_vals = np.maximum(0, final_spots - long_k) - np.maximum(0, final_spots - short_k)
                final_pnl[active_mask] = exp_vals - debit
            
            # Stats
            avg_roi = np.mean(final_pnl) / debit * 100
            win_rate = np.sum(final_pnl > 0) / self.regime.n_paths * 100
            sharpe = np.mean(final_pnl) / (np.std(final_pnl) + 1e-6)
            stop_pct = stop_count / self.regime.n_paths * 100
            
            results.append({
                'long': long_k,
                'short': short_k,
                'debit': debit,
                'target': target,
                'stop': stop,
                'avg_roi': round(avg_roi, 1),
                'win_rate': round(win_rate, 1),
                'sharpe': round(sharpe, 3),
                'stop_pct': round(stop_pct, 1),
                'avg_days': round(np.mean(days_held), 1)
            })
            
        return pd.DataFrame(results).sort_values('sharpe', ascending=False)

if __name__ == "__main__":
    # This block is likely broken due to config changes, removing for now or should update if needed
    pass