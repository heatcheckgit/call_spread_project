import numpy as np
import pandas as pd
from scipy.stats import norm
from config import TRADING_DAYS_PER_YEAR

class ValuationEngine:
    @staticmethod
    def black_scholes_call_vectorized(S, K, T, r, sigma):
        # Avoid divide by zero in T
        T = np.maximum(T, 1e-5)
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return price

    @staticmethod
    def build_lookup_surface(strikes, regime, price_min, price_max, price_step=0.10):
        print(f"Generating Valuation Surface ({len(strikes)} Strikes)...")
        
        # 1. Price Axis
        price_axis = np.arange(price_min, price_max, price_step)
        
        # 2. Time Axis (TRADING DAYS -> YEARS)
        # We simulate from T=Max down to T=0
        # This aligns the grid column index [0] with Day 0 of simulation
        days_remaining = np.linspace(regime.n_steps, 0, regime.n_steps)
        time_axis = days_remaining / TRADING_DAYS_PER_YEAR
        
        # 3. Broadcasting
        S_grid = price_axis[:, np.newaxis]
        T_grid = time_axis[np.newaxis, :]
        
        surface = {}
        
        for k in strikes:
            grid_values = ValuationEngine.black_scholes_call_vectorized(
                S_grid, k, T_grid, regime.risk_free_rate, regime.volatility
            )
            surface[k] = {
                'grid': grid_values,
                'min_price': price_min,
                'step': price_step
            }
            
        return surface

    @staticmethod
    def lookup_price(surface_dict, strike, spots, day_idx):
        data = surface_dict[strike]
        min_p = data['min_price']
        step = data['step']
        grid = data['grid']
        
        # Spot -> Grid Index
        price_indices = np.round((spots - min_p) / step).astype(int)
        price_indices = np.clip(price_indices, 0, grid.shape[0] - 1)
        
        # Time -> Grid Index
        # Since simulation runs 0 -> n_steps, and our grid matches that order:
        return grid[price_indices, day_idx]

if __name__ == "__main__":
    # Test block disabled as REGIME is no longer global
    pass