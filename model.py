
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


# =====================================
# 1. LOAD AND CLEAN DATA
# =====================================

def load_data(file):

    df = pd.read_csv(file)

    # Clean column names
    df.columns = df.columns.str.strip().str.upper()

    # Save customer IDs
    if "CUST_ID" in df.columns:
        customer_ids = df["CUST_ID"].copy()
    else:
        customer_ids = pd.Series(range(1, len(df) + 1))

    # Remove customer ID
    data = df.drop(columns=["CUST_ID"], errors="ignore")

    # Convert columns into numeric values
    for column in data.columns:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    # Handle infinite values
    data = data.replace([np.inf, -np.inf], np.nan)

    # Remove completely empty columns
    data = data.dropna(axis=1, how="all")

    # Fill missing values
    data = data.fillna(data.median())

    return df, data, customer_ids


# =====================================
# 2. FEATURE ENGINEERING
# =====================================

def feature_engineering(data):

    data = data.copy()

    # Credit utilization
    if "BALANCE" in data.columns and "CREDIT_LIMIT" in data.columns:

        data["CREDIT_UTILIZATION"] = (
            data["BALANCE"] /
            data["CREDIT_LIMIT"].replace(0, np.nan)
        )

    # Purchase to credit limit ratio
    if "PURCHASES" in data.columns and "CREDIT_LIMIT" in data.columns:

        data["PURCHASE_TO_LIMIT"] = (
            data["PURCHASES"] /
            data["CREDIT_LIMIT"].replace(0, np.nan)
        )

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.fillna(data.median())

    return data


# =====================================
# 3. DATA PREPROCESSING
# =====================================

def preprocess_data(data):

    model_data = data.copy()

    skewed_columns = [
        "BALANCE",
        "PURCHASES",
        "ONEOFF_PURCHASES",
        "INSTALLMENTS_PURCHASES",
        "CASH_ADVANCE",
        "CASH_ADVANCE_TRX",
        "PURCHASES_TRX",
        "CREDIT_LIMIT",
        "PAYMENTS",
        "MINIMUM_PAYMENTS"
    ]

    # Apply log transformation
    for column in skewed_columns:

        if column in model_data.columns:

            if (model_data[column] >= 0).all():

                model_data[column] = np.log1p(
                    model_data[column]
                )

    # Scale features
    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(model_data)

    return scaled_data


# =====================================
# 4. ELBOW METHOD
# =====================================

def elbow_method(scaled_data):

    inertia_values = []

    for k in range(2, 9):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(scaled_data)

        inertia_values.append(model.inertia_)

    elbow_df = pd.DataFrame({
        "Number of Clusters": range(2, 9),
        "Inertia": inertia_values
    })

    return elbow_df


# =====================================
# 5. KMEANS CLUSTERING
# =====================================

def apply_kmeans(scaled_data, number_of_clusters):

    kmeans = KMeans(
        n_clusters=number_of_clusters,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(scaled_data)

    return labels


# =====================================
# 6. MODEL EVALUATION
# =====================================

def evaluate_model(scaled_data, labels):

    score = silhouette_score(
        scaled_data,
        labels,
        sample_size=min(2000, len(scaled_data)),
        random_state=42
    )

    return score


# =====================================
# 7. PCA
# =====================================

def apply_pca(scaled_data, labels):

    pca = PCA(n_components=2)

    pca_data = pca.fit_transform(scaled_data)

    pca_df = pd.DataFrame(
        pca_data,
        columns=["PCA 1", "PCA 2"]
    )

    pca_df["Cluster"] = labels.astype(str)

    explained_variance = sum(
        pca.explained_variance_ratio_
    ) * 100

    return pca_df, explained_variance
