import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import glob
import os

# 1. Setup paths
folder_path = r"C:\Users\ashwi\OneDrive\Desktop\TUTORIAL_ROUND_1"
price_files = sorted(glob.glob(os.path.join(folder_path, "prices_round_0_day_*.csv")))

class MarketVisualizer:
    def __init__(self, price_list):
        self.price_list = price_list
        self.index = 0
        
        self.fig, (self.ax1, self.ax2, self.ax3) = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
        plt.subplots_adjust(bottom=0.15, hspace=0.3) 
        
        self.update_plot()
        
        # Navigation Buttons
        ax_prev = plt.axes([0.7, 0.03, 0.1, 0.05])
        self.btn_prev = Button(ax_prev, 'Previous')
        self.btn_prev.on_clicked(self.prev)
        
        ax_next = plt.axes([0.81, 0.03, 0.1, 0.05])
        self.btn_next = Button(ax_next, 'Next')
        self.btn_next.on_clicked(self.next)
        
        plt.show()

    def update_plot(self):
        for ax in [self.ax1, self.ax2, self.ax3]:
            ax.clear()
            ax.grid(True, linestyle='--', alpha=0.4)
        
        # Load Price Data
        price_file = self.price_list[self.index]
        day_num = price_file.split('_')[-1].replace('.csv', '') # Extracts "-1" or "-2"
        df_price = pd.read_csv(price_file, sep=';')
        
        # Try to find matching Trade Data (e.g., trades_round_0_day_-1.csv)
        trade_file = os.path.join(folder_path, f"trades_round_0_day_{day_num}.csv")
        df_trades = pd.DataFrame()
        if os.path.exists(trade_file):
            df_trades = pd.read_csv(trade_file, sep=';')

        # --- Plot 1: TOMATOES ---
        t_price = df_price[df_price['product'] == 'TOMATOES']
        self.ax1.plot(t_price['timestamp'], t_price['mid_price'], color='tomato', alpha=0.7, label='Price')
        
        if not df_trades.empty:
            t_trades = df_trades[df_trades['symbol'] == 'TOMATOES']
            self.ax1.scatter(t_trades['timestamp'], t_trades['price'], color='blue', s=30, label='Trades', zorder=5)
        
        self.ax1.set_title(f'TOMATOES (Day {day_num})', fontweight='bold')
        self.ax1.legend(loc='upper right')

        # --- Plot 2: EMERALDS ---
        e_price = df_price[df_price['product'] == 'EMERALDS'].copy()
        e_price['smooth'] = e_price['mid_price'].rolling(window=10, min_periods=1).mean()
        self.ax2.plot(e_price['timestamp'], e_price['smooth'], color='mediumseagreen', alpha=0.7, label='Price')
        
        if not df_trades.empty:
            e_trades = df_trades[df_trades['symbol'] == 'EMERALDS']
            self.ax2.scatter(e_trades['timestamp'], e_trades['price'], color='blue', s=30, label='Trades', zorder=5)
            
        self.ax2.set_title(f'EMERALDS (Day {day_num})', fontweight='bold')
        self.ax2.legend(loc='upper right')

        # --- Plot 3: PROFIT / LOSS ---
        total_pnl = df_price.groupby('timestamp')['profit_and_loss'].sum()
        self.ax3.plot(total_pnl.index, total_pnl.values, color='dodgerblue', linewidth=2)
        self.ax3.fill_between(total_pnl.index, total_pnl.values, color='dodgerblue', alpha=0.1)
        self.ax3.axhline(0, color='black', linewidth=1)
        self.ax3.set_title('Cumulative PnL', fontweight='bold')
        
        self.fig.canvas.draw_idle()

    def next(self, event):
        self.index = (self.index + 1) % len(self.price_list)
        self.update_plot()

    def prev(self, event):
        self.index = (self.index - 1) % len(self.price_list)
        self.update_plot()

viewer = MarketVisualizer(price_files)
