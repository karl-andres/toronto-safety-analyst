from sklearn.preprocessing import LabelEncoder
from get_mci_data import fetch_mci_data

import pandas as pd

from sklearn.ensemble import RandomForestRegressor

def predict_crimes():
    print("fetching data...")
    df = fetch_mci_data()

    crime_types = ['ASSAULT', 'AUTO THEFT', 'BREAK AND ENTER', 'ROBBERY', 'THEFT OVER']

    # Encode neighbourhoods
    le = LabelEncoder()
    df["NEIGHBOURHOOD_CODE"] = le.fit_transform(df["NEIGHBOURHOOD_158"])

    # Features (X): OCC_YEAR + NEIGHBOURHOOD_CODE
    X = df[['OCC_YEAR', 'NEIGHBOURHOOD_CODE']] 

    # Train one Random Forest per crime type
    print("training...")
    models = {}
    for crime in crime_types:
        y = df[crime]
        rf = RandomForestRegressor(n_estimators=200, random_state=42)
        rf.fit(X, y)
        models[crime] = rf

    # Predict for future years
    future_years = [2025, 2026]
    future_rows = []

    print("generating predicitons...")
    for year in future_years:
        for i, hood in enumerate(le.classes_):
            X_future = pd.DataFrame({'OCC_YEAR':[year], 'NEIGHBOURHOOD_CODE':[i]})
            prediction = {crime: models[crime].predict(X_future)[0] for crime in crime_types}
            prediction.update({'NEIGHBOURHOOD_158': hood, 'OCC_YEAR': year})
            future_rows.append(prediction)

    future_df = pd.DataFrame(future_rows)

    # Round predicted counts
    for crime in crime_types:
        future_df[crime] = future_df[crime].round(0).astype(int)

    print("transforming...")

    future_df["NEIGHBOURHOOD_158_CLEANED"] = future_df["NEIGHBOURHOOD_158"].str.replace(r"\s*\(\d+\)$", "", regex=True)
    future_df = future_df.drop("NEIGHBOURHOOD_158", axis=1)

    renamed = future_df.rename(columns={
    "NEIGHBOURHOOD_158_CLEANED": "AREA_NAME"
    })
    # melt long → each row = (neighbourhood, year, crime type, count)
    melted = renamed.melt(
        id_vars=["AREA_NAME", "OCC_YEAR"],
        value_vars=["ASSAULT", "AUTO THEFT", "BREAK AND ENTER", "ROBBERY", "THEFT OVER"],
        var_name="CRIME_TYPE",
        value_name="COUNT"
    )

    # normalize column names to match schema format
    melted["CRIME_TYPE"] = (
        melted["CRIME_TYPE"]
        .str.replace(" ", "")
        .str.replace("AND", "")
        .str.replace("THEFTOVER", "THEFTOVER")
        .str.replace("AUTOTHEFT", "AUTOTHEFT")
        .str.replace("BREAKENTER", "BREAKENTER")
    )

    # pivot wide → columns like ASSAULT_2025, ROBBERY_2026, etc.
    wide = melted.pivot_table(
        index=["AREA_NAME"],
        columns=["CRIME_TYPE", "OCC_YEAR"],
        values="COUNT",
        fill_value=0
    )

    # flatten multiindex columns
    wide.columns = [f"{crime}_{year}" for crime, year in wide.columns]
    wide = wide.reset_index()

    # reorder columns for neatness
    cols = ["AREA_NAME"] + \
        [col for col in wide.columns if col not in ["AREA_NAME"]]

    wide = wide[cols]

    return wide