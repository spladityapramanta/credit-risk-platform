import duckdb
import pandas as pd
import os
from sql_queries import MAIN_JOIN_QUERY

def main():
    print("Connecting to DuckDB...")
    con = duckdb.connect(database=':memory:')
    
    print("Executing join query across CSVs (this may take a minute)...")
    # Execute the query and fetch as pandas DataFrame
    df = con.execute(MAIN_JOIN_QUERY).df()
    
    print(f"Dataset shape: {df.shape}")
    
    # Save the processed data
    output_dir = 'data/processed'
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, 'processed_train_data.parquet')
    print(f"Saving to {output_path}...")
    df.to_parquet(output_path, index=False)
    
    print("Data processing complete!")

if __name__ == '__main__':
    main()
