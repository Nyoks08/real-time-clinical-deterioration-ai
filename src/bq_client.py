from google.cloud import bigquery
from src.config import GCP_PROJECT_ID

def get_bigquery_client() -> bigquery.Client:
    """
    Create and return a BigQuery client.
    """
    return bigquery.Client(project=GCP_PROJECT_ID)