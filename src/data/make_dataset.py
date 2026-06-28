"""
make_dataset.py

This script is responsible for executing the data engineering pipeline.
It connects to an in-memory DuckDB database, runs a complex SQL query
to join multiple raw CSV files, and exports the cleansed dataset into a 
highly optimized Parquet file for downstream machine learning tasks.
"""

import duckdb
import pandas as pd
import os
from sql_queries import MAIN_JOIN_QUERY

def main():
    """
    Main execution function for the data pipeline.
    Connects to DuckDB, executes the join query, and saves the output.
    """
    print("Connecting to DuckDB...")
    # Initialize an in-memory DuckDB connection for fast analytical processing
    con = duckdb.connect(database=':memory:')
    
    print("Executing join query across CSVs (this may take a minute)...")
    # Execute the complex SQL join query and fetch the result directly into a Pandas DataFrame
    df = con.execute(MAIN_JOIN_QUERY).df()
    
    print(f"Dataset shape: {df.shape}")
    
    # Ensure the output directory exists
    output_dir = 'data/processed'
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the processed dataset as a Parquet file for fast loading and compression
    output_path = os.path.join(output_dir, 'processed_train_data.parquet')
    print(f"Saving to {output_path}...")
    df.to_parquet(output_path, index=False)
    
    print("Data processing complete!")

if __name__ == '__main__':
    main()
