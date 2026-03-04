import pandas as pd
from src.bq_client import get_bigquery_client

def run_query(query: str) -> pd.DataFrame:
    """
    Run a SQL query in BigQuery and return the result as a pandas DataFrame.
    """
    client = get_bigquery_client()
    return client.query(query).to_dataframe()