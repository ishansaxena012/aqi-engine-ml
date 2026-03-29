
import pandas as pd
import joblib
import argparse
import sys
import numpy as np

def engineer_features(df):
    df['Date'] = pd.to_datetime(df['Date'])
    df['month'] = df['Date'].dt.month
    df['day_of_week'] = df['Date'].dt.dayofweek
    
    # Ratios and Lags
    df['PM_NO2_ratio'] = df['PM2.5'] / (df['NO2'] + 0.1)
    df['PM2.5_lag1'] = df.groupby('City')['PM2.5'].shift(1).fillna(df['PM2.5'].median())
    df['PM2.5_7day_mean'] = df.groupby('City')['PM2.5'].transform(lambda x: x.rolling(7, min_periods=1).mean())
    df['is_winter'] = df['month'].apply(lambda x: 1 if x in [11, 12, 1] else 0)
    
    for col in ['City', 'season']:
        if df[col].dtype == 'object':
            df[col] = pd.factorize(df[col])[0]
            
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    try:
        model = joblib.load('best_model.pkl')
        le = joblib.load('label_encoder.pkl')
        df = pd.read_csv(args.input)
        
        df = engineer_features(df)
        
        FEATURE_COLS = ['PM2.5', 'NO2', 'month', 'day_of_week', 'City', 'season', 
                        'PM_NO2_ratio', 'PM2.5_lag1', 'is_winter', 'PM2.5_7day_mean']
        
        X = df[FEATURE_COLS].astype(float).values
        
        preds = model.predict(X)
        df['AQI_Bucket'] = le.inverse_transform(preds)
        
        df[['City', 'StationId', 'Date', 'AQI_Bucket']].to_csv(args.output, index=False)
        print("Success!")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
