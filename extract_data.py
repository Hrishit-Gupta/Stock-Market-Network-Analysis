import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import time

# Read the input CSV file
input_file = 'ind_nifty200list.csv'
output_file = 'nifty200_stock_data.csv'

# Read the company list
df_companies = pd.read_csv(input_file)

# List to store all stock data
all_stock_data = []

# Define the date range (last 1 year of data)
end_date = datetime.now()
start_date = end_date - timedelta(days=365)

print(f"Starting to fetch stock data for {len(df_companies)} companies...")
print(f"Date range: {start_date.date()} to {end_date.date()}\n")

# Iterate through each company
for index, row in df_companies.iterrows():
    company_name = row['Company Name']
    symbol = row['Symbol']
    
    # Yahoo Finance uses .NS suffix for NSE (National Stock Exchange) listed stocks
    yf_symbol = f"{symbol}.NS"
    
    try:
        print(f"[{index + 1}/{len(df_companies)}] Fetching data for {company_name} ({symbol})...")
        
        # Fetch stock data
        stock = yf.Ticker(yf_symbol)
        hist = stock.history(start=start_date, end=end_date)
        
        if not hist.empty:
            # Add company information to each row
            hist['Company_Name'] = company_name
            hist['Symbol'] = symbol
            hist['Industry'] = row['Industry']
            hist['Date'] = hist.index
            
            # Reset index to make Date a column
            hist.reset_index(drop=True, inplace=True)
            
            all_stock_data.append(hist)
            print(f"  ✓ Successfully fetched {len(hist)} records")
        else:
            print(f"  ✗ No data available for {symbol}")
        
        # Add a small delay to avoid overwhelming the API
        time.sleep(0.5)
        
    except Exception as e:
        print(f"  ✗ Error fetching data for {symbol}: {str(e)}")
        continue

# Combine all data into a single DataFrame
if all_stock_data:
    print("\nCombining all data...")
    df_final = pd.concat(all_stock_data, ignore_index=True)
    
    # Reorder columns for better readability
    columns_order = ['Date', 'Company_Name', 'Symbol', 'Industry', 'Open', 'High', 'Low', 'Close', 'Volume']
    # Add any additional columns that might exist
    other_columns = [col for col in df_final.columns if col not in columns_order]
    df_final = df_final[columns_order + other_columns]
    
    # Save to CSV
    df_final.to_csv(output_file, index=False)
    
    print(f"\n{'='*60}")
    print(f"✓ Data extraction complete!")
    print(f"✓ Total records saved: {len(df_final)}")
    print(f"✓ Output file: {output_file}")
    print(f"{'='*60}")
    
    # Display summary statistics
    print("\nSummary:")
    print(f"  - Companies with data: {df_final['Symbol'].nunique()}")
    print(f"  - Date range: {df_final['Date'].min()} to {df_final['Date'].max()}")
    print(f"  - Total data points: {len(df_final)}")
else:
    print("\n✗ No data was fetched. Please check your internet connection and symbol formats.")