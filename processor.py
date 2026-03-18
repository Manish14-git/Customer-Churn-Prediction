import pandas as pd

def load_and_preprocess():
    df = pd.read_csv("data.csv")

    # Drop ID column
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    # Convert TotalCharges
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df.dropna(inplace=True)

    # Convert target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Convert categorical
    df = pd.get_dummies(df, drop_first=True)

    return df