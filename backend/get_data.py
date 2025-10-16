import json
from io import StringIO
from typing import Any, Dict

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import shape

# Toronto Open Data is stored in a CKAN instance. It's APIs are documented here:
# https://docs.ckan.org/en/latest/api/

# To hit our API, you'll be making requests to:
base_url = "https://ckan0.cf.opendata.inter.prod-toronto.ca"

# Datasets are called "packages". Each package can contain many "resources"
# To retrieve the metadata for this package and its resources, use the package name in this page's URL:
url = base_url + "/api/3/action/package_show"
params = { "id": "neighbourhood-crime-rates"}
package = requests.get(url, params = params).json()

def fetch_data(package: Dict[str, Any]) -> Dict[str, Any]:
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