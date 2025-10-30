import json
from typing import Optional

import requests
import pandas as pd
import geopandas as gpd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from shapely import wkt
from shapely.geometry import mapping
from rapidfuzz import process, fuzz

from predict import predict_crimes
from get_data import fetch_data

app = FastAPI()

class LocationInput(BaseModel):
    location: str

# Load GeoDataFrame of CSV file on startup
base_url = "https://ckan0.cf.opendata.inter.prod-toronto.ca"
url = base_url + "/api/3/action/package_show"
params = { "id": "neighbourhood-crime-rates"}
package = requests.get(url, params = params).json()

# ALL DATA
gdf = fetch_data(package, base_url, url)
predicted_df = predict_crimes()

# Calculate avg crime rate in each neighbourhood
crime_columns = [col for col in gdf.columns if "RATE" in col]
gdf["AVG_CRIME_RATE"] = gdf[crime_columns].mean(axis=1)

merged_gdf = gdf.merge(predicted_df, on="AREA_NAME", how="left")

# Set index for easy lookup
merged_gdf.set_index('AREA_NAME', inplace=True)

# Store list of valid neighbourhood names
VALID_NEIGHBOURHOODS = merged_gdf.index.tolist()

print(f"Loaded {len(VALID_NEIGHBOURHOODS)} neighbourhoods")


# Helper functions for safe conversions
def safe_int(value):
    """Safely convert value to int, handling NaN/None/inf"""
    try:
        if pd.isna(value) or value in [float('inf'), float('-inf')]:
            return None
        return int(value)
    except (ValueError, TypeError, OverflowError):
        return None


def safe_float(value):
    """Safely convert value to float, handling NaN/None/inf"""
    try:
        if pd.isna(value):
            return None
        # Check for infinity
        float_val = float(value)
        if float_val in [float('inf'), float('-inf')]:
            return None
        return float_val
    except (ValueError, TypeError, OverflowError):
        return None


def find_best_match(location: str, threshold: int = 80) -> tuple[Optional[str], int]:
    """
    Find the best matching neighbourhood name using fuzzy matching.
    
    Args:
        location: The input location string
        threshold: Minimum similarity score (0-100) to consider a match
        
    Returns:
        Tuple of (matched_name, score) or (None, 0) if no good match
    """
    result = process.extractOne(
        location,
        VALID_NEIGHBOURHOODS,
        scorer=fuzz.WRatio,
        score_cutoff=threshold
    )
    
    if result:
        matched_name, score, _ = result
        return matched_name, score
    return None, 0


@app.get("/neighbourhoods")
def list_neighbourhoods():
    """Return list of all valid neighbourhood names"""
    return {
        "neighbourhoods": VALID_NEIGHBOURHOODS,
        "count": len(VALID_NEIGHBOURHOODS)
    }


@app.post("/validate-location")
def validate_location(data: LocationInput):
    """
    Validate and correct a location name without returning geometry.
    Useful for the AI to verify location names before requesting geometry.
    """
    if data.location in merged_gdf.index:
        return {
            "valid": True,
            "matched_name": data.location,
            "match_score": 100
        }
    
    matched_location, match_score = find_best_match(data.location, threshold=70)
    
    if matched_location:
        return {
            "valid": True,
            "matched_name": matched_location,
            "original_query": data.location,
            "match_score": match_score,
            "message": f"Corrected '{data.location}' to '{matched_location}'"
        }
    else:
        return {
            "valid": False,
            "original_query": data.location,
            "suggestions": [name for name, score, _ in process.extract(
                data.location,
                VALID_NEIGHBOURHOODS,
                scorer=fuzz.WRatio,
                limit=5
            )]
        }


@app.post("/geometry")
def get_geometry(data: LocationInput):
    """
    Get GeoJSON Feature for a Toronto neighbourhood.
    Uses fuzzy matching to handle approximate location names.
    """
    # Try exact match first
    if data.location in merged_gdf.index:
        matched_location = data.location
        match_score = 100
    else:
        # Use fuzzy matching
        matched_location, match_score = find_best_match(data.location, threshold=70)

        if not matched_location: 
            closest = process.extract(
                data.location,
                VALID_NEIGHBOURHOODS,
                scorer=fuzz.WRatio,
                limit=5
            )
            closest_names = [name for name, score, _ in closest]
            
            raise HTTPException(
                status_code=404,
                detail={
                    "error": f"Location '{data.location}' not found in Toronto neighbourhoods",
                    "message": "Please check the spelling or try one of these nearby areas",
                    "suggestions": closest_names,
                    "suggestion_scores": [{"name": name, "score": score} for name, score, _ in closest]
                }
            )
    
    # Get geometry and crime data
    neighbourhood_data = merged_gdf.loc[matched_location]
    geom = neighbourhood_data['geometry']
    
    # Check if geometry is already a Shapely object or WKT string
    if isinstance(geom, str):
        geom = wkt.loads(geom)
    
    # Convert to GeoJSON-like dict
    geojson_obj = mapping(geom)

    # Safely convert crime columns to dict, handling NaN/inf values
    safe_crime_data = {
        col: safe_float(neighbourhood_data[col]) 
        for col in crime_columns
    }

    # Wrap as GeoJSON Feature with relevant properties
    feature = {
        "type": "Feature",
        "geometry": geojson_obj,
        "properties": {
            "location": matched_location,
            "original_query": data.location,
            "match_score": match_score,
            "avg_crime_rate": safe_float(neighbourhood_data['AVG_CRIME_RATE']),
            "population_2024": safe_int(neighbourhood_data['POPULATION_2024']),
        }
    }
    
    return feature


@app.post("/crime-stats")
def get_crime_stats(data: LocationInput):
    """
    Get comprehensive crime statistics for a Toronto neighbourhood.
    Returns all crime data without geometry (for AI analysis and text response).
    """
    # Try exact match first
    if data.location in merged_gdf.index:
        matched_location = data.location
        match_score = 100
    else:
        # Use fuzzy matching
        matched_location, match_score = find_best_match(data.location, threshold=70)
        
        if not matched_location:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": f"Location '{data.location}' not found in Toronto neighbourhoods",
                    "message": "Please check the spelling or try one of these nearby areas",
                    "suggestions": [name for name, score, _ in process.extract(
                        data.location,
                        VALID_NEIGHBOURHOODS,
                        scorer=fuzz.WRatio,
                        limit=5
                    )]
                }
            )
    
    # Get all data for the neighbourhood
    neighbourhood_data = merged_gdf.loc[matched_location]
    
    # Organize crime data by type
    crime_types = ['ASSAULT', 'AUTOTHEFT', 'BIKETHEFT', 'BREAKENTER', 
                   'HOMICIDE', 'ROBBERY', 'SHOOTING', 'THEFTFROMMV', 'THEFTOVER']
    
    years = list(range(2014, 2027))
    
    # Build comprehensive crime statistics
    crime_stats = {
        "neighbourhood": matched_location,
        "original_query": data.location,
        "match_score": match_score,
        "population_2024": safe_int(neighbourhood_data['POPULATION_2024']),
        "avg_crime_rate": safe_float(neighbourhood_data['AVG_CRIME_RATE']),
        "crime_data": {}
    }
    
    # Add data for each crime type
    for crime_type in crime_types:
        counts = {
            str(year): safe_int(neighbourhood_data.get(f"{crime_type}_{year}", None))
            for year in years
        }
        rates = {
            str(year): safe_float(neighbourhood_data.get(f"{crime_type}_RATE_{year}", None))
            for year in years
        }
        
        # Calculate totals and averages, excluding None values
        valid_counts = [v for v in counts.values() if v is not None]
        valid_rates = [v for v in rates.values() if v is not None]
        
        crime_stats["crime_data"][crime_type.lower()] = {
            "counts": counts,
            "rates": rates,
            "total_2014_2024": sum(valid_counts) if valid_counts else None,
            "avg_rate_2014_2024": round(sum(valid_rates) / len(valid_rates), 2) if valid_rates else None,
            "latest_count_2024": safe_int(neighbourhood_data[f"{crime_type}_2024"]),
            "latest_rate_2024": safe_float(neighbourhood_data[f"{crime_type}_RATE_2024"]),
            "data_available_years": len(valid_counts)
        }
    
    # Add trend analysis (comparing 2024 to 2014)
    crime_stats["trends"] = {}
    for crime_type in crime_types:
        count_2014 = safe_int(neighbourhood_data[f"{crime_type}_2014"])
        count_2024 = safe_int(neighbourhood_data[f"{crime_type}_2024"])
        
        # Only calculate trend if both values exist
        if count_2014 is not None and count_2024 is not None:
            if count_2014 > 0:
                pct_change = ((count_2024 - count_2014) / count_2014) * 100
            else:
                pct_change = 100.0 if count_2024 > 0 else 0.0
                
            crime_stats["trends"][crime_type.lower()] = {
                "percent_change_2014_2024": round(pct_change, 1),
                "direction": "increased" if pct_change > 5 else "decreased" if pct_change < -5 else "stable",
                "count_2014": count_2014,
                "count_2024": count_2024
            }
        else:
            # Missing data
            crime_stats["trends"][crime_type.lower()] = {
                "percent_change_2014_2024": None,
                "direction": "insufficient_data",
                "count_2014": count_2014,
                "count_2024": count_2024,
                "note": "Missing data for one or both years"
            }
    
    return crime_stats