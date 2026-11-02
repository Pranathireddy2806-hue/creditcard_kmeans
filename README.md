
# 💳 Credit Card Customer Behaviour Analysis using K-Means

## 📌 Project Overview

This project uses Unsupervised Machine Learning to
segment credit card customers based on their spending
patterns, payment behaviour and credit card usage.

K-Means Clustering is used to identify customers
with similar behavioural patterns without using
predefined labels.

PCA (Principal Component Analysis) is used for
dimensionality reduction and visualization of
customer segments.

An interactive dashboard is developed using Streamlit.

## 🎯 Problem Statement

Credit card companies have customers with different
spending habits, payment patterns and credit usage.

Understanding these behaviours helps financial
institutions:

- Identify different customer groups.
- Understand spending patterns.
- Analyze credit card usage.
- Identify high cash advance users.
- Develop targeted marketing strategies.

## 📊 Dataset

Dataset Name: Credit Card Dataset for Clustering

Source: Kaggle

Dataset Link:
https://www.kaggle.com/datasets/arjunbhasin2013/ccdata

The dataset contains approximately 8,950 customer
records and 18 original features representing
credit card usage over six months.

### Important Features

- BALANCE
- PURCHASES
- ONEOFF_PURCHASES
- INSTALLMENTS_PURCHASES
- CASH_ADVANCE
- PURCHASES_FREQUENCY
- CASH_ADVANCE_FREQUENCY
- CREDIT_LIMIT
- PAYMENTS
- MINIMUM_PAYMENTS
- PRC_FULL_PAYMENT
- TENURE

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly

## 🤖 Machine Learning Algorithms and Techniques

### 1. K-Means Clustering

Used to group customers based on similar credit
card spending and payment behaviour.

### 2. PCA (Principal Component Analysis)

Used to reduce the original feature dimensions
into two components for visualization.

### 3. Elbow Method

Used to identify a suitable number of clusters.

### 4. Silhouette Score

Used to evaluate the quality of customer clusters.

### 5. StandardScaler

Used to scale features before applying K-Means.

## 🔄 Project Workflow

1. Dataset collection
2. Data loading
3. Data cleaning
4. Handling missing values
5. Feature engineering
6. Exploratory Data Analysis
7. Log transformation
8. Feature scaling
9. Finding optimal clusters using Elbow Method
10. Applying K-Means Clustering
11. Model evaluation using Silhouette Score
12. PCA visualization
13. Customer segment analysis
14. Interactive dashboard development

## 📁 Project Structure

CreditCard-KMeans/

    app.py
    model.py
    requirements.txt
    README.md
    .gitignore
     CC GENERAL.csv

### File Description

- app.py: Contains the Streamlit user interface,
  dashboard and visualizations for the credit card dataset.

- model.py: Contains data preprocessing,
  feature engineering, K-Means clustering,
  PCA and model evaluation functions.

- requirements.txt: Contains required Python libraries.

- CC GENERAL.csv: The fixed Kaggle credit card dataset used by the dashboard.

## ⚙️ Installation and Setup

### Step 1: Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

### Step 2: Navigate to the project folder

cd CreditCard-KMeans

### Step 3: Create a virtual environment

python -m venv venv

### Step 4: Activate the environment

For Windows:

venv\Scripts\activate

### Step 5: Install dependencies

python -m pip install -r requirements.txt

### Step 6: Download the dataset

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/arjunbhasin2013/ccdata

Place the dataset CSV in the project folder.

Rename the file to:

CC GENERAL.csv

### Step 7: Run the application

streamlit run app.py

The application will open in your default browser.

## 📈 Dashboard Features

- Colorful, interactive dashboard dedicated to the credit card customer dataset
- Dataset overview and feature correlation heatmap
- Interactive spending behavior exploration
- Adjustable K-Means customer groups and elbow visualization
- Plain-language segment names based on each group's most distinctive behavior
- Silhouette score and PCA customer map
- Customer group profiles and customer ID lookup
- Downloadable segmentation results

The app loads this project dataset automatically. It does not provide an upload
or dataset-selection control.

## 💼 Business Applications

This project can help financial institutions:

- Understand customer spending behaviour.
- Identify different customer segments.
- Develop personalized marketing campaigns.
- Analyze customer purchasing patterns.
- Improve customer engagement strategies.

## ⚠️ Limitations

- Clusters are algorithm-generated groups,
  not predefined customer categories.
- The dataset represents historical behaviour.
- Clustering quality depends on feature selection,
  preprocessing and parameter selection.
- Business interpretations require further validation.

## 🚀 Future Improvements

- Implement DBSCAN clustering.
- Implement Hierarchical Clustering.
- Compare multiple clustering algorithms.
- Add additional clustering evaluation metrics.
- Improve customer segment profiling.
- Deploy the application online.
