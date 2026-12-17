# Steel Temperature Predictor

This was my final project for my Predictive Analytics course in Fall 2026.

I currently work in steel manufacturing as an electric arc furnace operator and wanted to see if I could apply what I learned in class to a process I'm familiar with.

The goal was to determine whether cumulative transformer operating time could be used to predict molten steel temperature.

## What I Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Data Cleaning

A large portion of this project was spent cleaning and combining the datasets. The original data contained missing values, duplicate entries and inconsistent formatting.

I filtered out unrealistic measurements, converted timestamps and calculated cumulative transformer operating time for each heat. I then matched this information with the corresponding temperature measurements.

## Model

I used linear regression to test the relationship between transformer operating time and steel temperature.

I split the data into 80% training and 20% testing using GroupShuffleSplit to prevent measurements from the same heat from appearing in both sets.

## Results

The model achieved an R² score of approximately 0.05, which was much lower than I had hoped for.

Transformer operating time alone was not a reliable predictor of steel temperature. This makes sense considering how many other variables affect temperature during the steelmaking process.

![Actual vs Predicted](prediction_plot.png)

![Regression Plot](regression_plot.png)

![Residual Plot](residual_plot.png)

## Files

- `cleaner.py` — Data cleaning and preparation
- `model.py` — Model training and evaluation
- `visualization.py` — Graphs and visualizations
- `main.py` — Main script
- `requirements.txt` — Project dependencies

## Setup

Install the required Python packages:

```bash
pip install -r requirements.txt
```

The dataset was obtained from Kaggle and is not included in this repository due to its size.

## Future Plans

I'd like to revisit this project as I learn more about machine learning and incorporate additional variables such as:

- Oxygen and natural gas consumption
- Chemical composition
- Added materials
- Furnace downtime
- Electrical power input

Although the model wasn't particularly accurate, this project helped me better understand data preprocessing, feature engineering and the limitations of using a single variable to model a complex industrial process.

## Author

Mario Rosales

Computer Science student at Doña Ana Community College.