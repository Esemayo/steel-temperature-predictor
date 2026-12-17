import pandas as pd
from cleaner import load_data, remove_duplicates, convert_datetime, filter_minimum, convert_decimal, convert_duration, remove_missing, filter_maximum
from model import train_model
from visualization import regression_plot, prediction_plot, residual_plot
file_path = "data/eaf_temp.csv"
df = load_data(file_path)
df = remove_duplicates(df)
df = convert_datetime(df, "DATETIME")
df = filter_minimum(df, "TEMP", 1500)
temp_df = df
transformer_df = load_data("data/eaf_transformer.csv")
transformer_df = remove_duplicates(transformer_df)
transformer_df = convert_datetime(transformer_df, "STARTTIME")
transformer_df = convert_decimal(transformer_df, "MW")
transformer_df = convert_duration(transformer_df, "DURATION")
transformer_df = remove_missing(transformer_df)
transformer_df = filter_minimum(transformer_df, "MW", 0)
transformer_df = filter_maximum(transformer_df, "MW", 100)
transformer_df = filter_minimum(transformer_df, "DURATION", 1)
transformer_df["ENDTIME"] = (transformer_df["STARTTIME"] + pd.to_timedelta(transformer_df["DURATION"], unit="s"))
transformer_df = transformer_df.sort_values("ENDTIME")
transformer_df["TOTAL_DURATION"] = (transformer_df.groupby("HEATID")["DURATION"].cumsum())
merged_df = pd.merge_asof(
    temp_df.sort_values("DATETIME"),
    transformer_df.sort_values("ENDTIME"),
    left_on="DATETIME",
    right_on="ENDTIME",
    by="HEATID",
    direction="backward"
)
merged_df = merged_df.dropna(subset=["TOTAL_DURATION"])
print(merged_df.head())
print(merged_df.shape)
merged_df.to_csv("data/cleaned_data.csv", index=False)
model, x_test, y_test, predictions = train_model(merged_df)
regression_plot(x_test, y_test, predictions)
prediction_plot(y_test, predictions)
residual_plot(y_test, predictions)