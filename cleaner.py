import pandas as pd
def load_data(file_path):
    df = pd.read_csv(file_path)
    return df
def remove_duplicates(df):
    return df.drop_duplicates()
def convert_datetime(df, column):
    df[column] = pd.to_datetime(df[column])
    return df
def filter_minimum(df, column, minimum):
   return df[df[column] >= minimum]
def convert_decimal(df, column):
    df[column] = pd.to_numeric(
        df[column].astype(str).str.replace(",", "."),
        errors="coerce"
        )
    return df
def convert_duration(df, column):
    duration = df[column].str.replace(" ", "")
    df[column] = pd.to_timedelta(
        "00:" + duration,
        errors="coerce"
    ).dt.total_seconds()
    return df
def remove_missing(df):
    return df.dropna()
def filter_maximum(df, column, maximum):
    return df[df[column] <= maximum]