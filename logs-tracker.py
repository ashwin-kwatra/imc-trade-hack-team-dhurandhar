import pandas as pd
import matplotlib.pyplot as plt
import json
import io
import os

# Path to your .log or .json file
log_file_path = r"C:\Users\ashwi\OneDrive\Desktop\kreetis 1.9k\102194.json"

def plot_trading_assistant_log(path):
    # 1. Load the JSON content
    try:
        with open(path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    # 2. Extract the activitiesLog string
    # In your screenshot, the CSV data is stored inside this key
    log_content = data.get("activitiesLog", "")
    
    if not log_content:
        print("No activitiesLog found in the file.")
        return

    # 3. Use io.StringIO to make the string behave like a file for pandas
    # We use sep=';' because the screenshot shows semicolon separators
    df = pd.read_csv(io.StringIO(log_content), sep=';')

    # 4. Separate Products
    df_tomatoes = df[df['product'] == 'TOMATOES']
    df_emeralds = df[df['product'] == 'EMERALDS'].copy()
    
    # Smooth Emeralds for better visuals
    df_emeralds['smooth_price'] = df_emeralds['mid_price'].rolling(window=10, min_periods=1).mean()

    # 5. Plotting
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f"Trading Assistant Log Analysis: {os.path.basename(path)}", fontsize=16)
    # Tomato Price
    ax1.plot(df_tomatoes['timestamp'], df_tomatoes['mid_price'], color='tomato', label='Tomato Price')
    ax1.set_ylabel('Price')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Emerald Price
    ax2.plot(df_emeralds['timestamp'], df_emeralds['smooth_price'], color='mediumseagreen', label='Emerald Price')
    ax2.set_ylabel('Price')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Profit and Loss
    # We group by timestamp to get the combined PnL of all products
    total_pnl = df.groupby('timestamp')['profit_and_loss'].sum()
    ax3.plot(total_pnl.index, total_pnl.values, color='dodgerblue', linewidth=2, label='Total PnL')
    ax3.fill_between(total_pnl.index, total_pnl.values, color='dodgerblue', alpha=0.1)
    ax3.axhline(0, color='black', linewidth=1)
    ax3.set_ylabel('PnL')
    ax3.set_xlabel('Timestamp')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

# Run the function
plot_trading_assistant_log(log_file_path)
