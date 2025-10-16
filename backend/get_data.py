import json
from io import StringIO
from typing import Any, Dict

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import shape

def fetch_data(package: Dict[str, Any], base_url: str, url: str) -> gpd.GeoDataFrame:
    """
    Download the datastore CSV dump, convert to GeoDataFrame,
    and configure the geometry column
    """
    # To get resource data:
    for idx, resource in enumerate(package["result"]["resources"]):

        # for datastore_active resources:
        if resource["datastore_active"]:

            # To get all records in CSV format:
            url = base_url + "/datastore/dump/" + resource["id"]
            resource_dump_data = requests.get(url).text
            df = pd.read_csv(StringIO(resource_dump_data))
            df['geometry'] = df['geometry'].apply(lambda x: shape(json.loads(x)))
            gdf = gpd.GeoDataFrame(df, geometry='geometry', crs="EPSG:4326")

            return gdf