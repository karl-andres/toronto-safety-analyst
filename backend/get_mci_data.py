# Aggregate MCI_data for model prediction

import json
from io import StringIO
from typing import Any, Dict

import pandas as pd
import requests

base_url = "https://ckan0.cf.opendata.inter.prod-toronto.ca"

def fetch_mci_data(base_url=base_url):
	 
    # Datasets are called "packages". Each package can contain many "resources"
    # To retrieve the metadata for this package and its resources, use the package name in this page's URL:
    url = base_url + "/api/3/action/package_show"
    params = { "id": "major-crime-indicators"}
    package = requests.get(url, params = params).json()
    
    # To get resource data:
    for idx, resource in enumerate(package["result"]["resources"]):
    
        # for datastore_active resources:
        if resource["datastore_active"]:
    
            # To get all records in CSV format:
            url = base_url + "/datastore/dump/" + resource["id"]
            resource_dump_data = requests.get(url).text
            df = pd.read_csv(StringIO(resource_dump_data))

            df = df[["NEIGHBOURHOOD_158", "OCC_YEAR", "MCI_CATEGORY"]]

            grouped = (
                df.groupby(["NEIGHBOURHOOD_158", "OCC_YEAR", "MCI_CATEGORY"])
                .size()
                .reset_index(name="CRIME_COUNT")
            )
        
            pivoted = grouped.pivot_table(
                index=["NEIGHBOURHOOD_158", "OCC_YEAR"],
                columns="MCI_CATEGORY",
                values="CRIME_COUNT",
                fill_value=0
            ).reset_index()

            # Rename columns to clean format (e.g., "Assault_2024")
            pivoted.columns = [
                f"{col}" if col in ["NEIGHBOURHOOD_158", "OCC_YEAR"] else f"{col.upper()}"
                for col in pivoted.columns
            ]
            return pivoted

    raise RuntimeError("No active datastore found for MCI dataset")