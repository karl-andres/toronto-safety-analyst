# Toronto Neighbourhood Safety API

A FastAPI service for assessing Toronto neighbourhood safety using official Toronto Police crime data (2014–2024), with ML-powered predictions for 2025–2026.

## Overview

This API provides crime statistics and safety insights for Toronto's 158 neighbourhoods. It combines historical crime data from the City of Toronto Open Data Portal with Random Forest predictions for future crime trends.

## Features

- **Crime Statistics**: Access detailed crime data across 9 categories (assault, auto theft, bike theft, break & enter, homicide, robbery, shooting, theft from motor vehicle, theft over)
- **Trend Analysis**: Compare crime rates between 2014–2024 with percentage changes
- **Predictions**: ML-generated forecasts for 2025–2026 using Random Forest regression
- **GeoJSON Support**: Returns neighbourhood boundaries for mapping applications

## Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/neighbourhoods` | GET | List all valid neighbourhood names |
| `/validate-location` | POST | Validate and correct a neighbourhood name |
| `/geometry` | POST | Get GeoJSON boundary for a neighbourhood |
| `/crime-stats` | POST | Get comprehensive crime statistics |

## Data Source

Crime data sourced from the [City of Toronto Open Data Portal](https://open.toronto.ca/dataset/neighbourhood-crime-rates/).

## Tech Stack

- FastAPI
- GeoPandas / Shapely
- scikit-learn (Random Forest)
- RapidFuzz (fuzzy matching)
