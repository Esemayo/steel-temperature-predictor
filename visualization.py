import matplotlib.pyplot as plt
def regression_plot(x_test, y_test, predictions):
    plt.figure(figsize=(10, 6))
    plt.scatter(
        x_test["TOTAL_DURATION"],
        y_test,
        alpha=0.15,
        s=5,
        label="Actual temperatures"
    )
    plt.plot(
        x_test["TOTAL_DURATION"],
        predictions,
        color="red",
        linewidth=2,
        label="Regression line"
    )
    plt.title("Transformer Duration vs Steel Temperature")
    plt.xlabel("Operating Duration (seconds)")
    plt.ylabel("Temperature (C)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("regression_plot.png", dpi=300)
    plt.close()
def prediction_plot(y_test, predictions):
    plt.figure(figsize=(10, 6))
    plt.scatter(
        y_test,
        predictions,
        alpha=0.15,
        s=5
    )
    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())
    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="red",
        linestyle="--",
        label="Perfect prediction"
    )
    plt.title("Actual vs Predicted Steel Temperature")
    plt.xlabel("Actual Temperature (°C)")
    plt.ylabel("Predicted Temperature (°C)")
    plt.xlim(minimum, maximum)
    plt.ylim(minimum, maximum)
    plt.gca().set_aspect("equal")
    plt.legend()
    plt.tight_layout()
    plt.savefig("prediction_plot.png", dpi=300)
    plt.close()
def residual_plot(y_test, predictions):
    residuals = y_test - predictions

    plt.figure(figsize=(10, 6))

    plt.hist(
        residuals,
        bins=50,
        edgecolor="black"
    )

    plt.axvline(
        x=0,
        color="red",
        linestyle="--",
        label="Zero error"
    )

    plt.title("Distribution of Prediction Errors")
    plt.xlabel("Residual (°C)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig("residual_plot.png", dpi=300)
    plt.close()