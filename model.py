from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score
import statsmodels.api as sm
def train_model(df):
    x = df[["TOTAL_DURATION"]]
    y = df["TEMP"]
    groups = df["HEATID"]
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=420
    )
    train_idx, test_idx = next(
        splitter.split(x, y, groups)
    )
    x_train = x.iloc[train_idx]
    x_test = x.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]
    model = LinearRegression()
    model.fit(x_train, y_train)
    print("Slope:", model.coef_)
    print("Intercept:", model.intercept_)
    predictions = model.predict(x_test)
    print("MAE:", mean_absolute_error(y_test, predictions))
    print("R2:", r2_score(y_test, predictions))
    x_stats = sm.add_constant(x_train)
    stats_model = sm.OLS(y_train, x_stats).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups.iloc[train_idx]}
    )
    print("P-values:", stats_model.pvalues)
    return model, x_test, y_test, predictions