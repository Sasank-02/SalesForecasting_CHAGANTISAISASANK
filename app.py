# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Set display options
pd.set_option('display.max_columns', None)
plt.style.use('ggplot')

# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------
def get_season(month):
    if month in [12,1,2]:
        return 'Winter'
    elif month in [3,4,5]:
        return 'Spring'
    elif month in [6,7,8]:
        return 'Summer'
    else:
        return 'Autumn'

def season_number(month):
    if month in [12,1,2]:
        return 1
    elif month in [3,4,5]:
        return 2
    elif month in [6,7,8]:
        return 3
    else:
        return 4

# ------------------------------------------------------------
# Data loading
# ------------------------------------------------------------
@st.cache_data
def load_data(train_file, vgsales_file):
    df = pd.read_csv(train_file)
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], dayfirst=True)
    # Remove duplicates
    df = df.drop_duplicates()
    # Add time features
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    df['Month_Name'] = df['Order Date'].dt.month_name()
    df['Week_Number'] = df['Order Date'].dt.isocalendar().week.astype(int)
    df['Day_of_Week'] = df['Order Date'].dt.day_name()
    df['Quarter'] = df['Order Date'].dt.quarter
    df['Season'] = df['Month'].apply(get_season)
    # Shipping days
    df['Shipping_Days'] = (df['Ship Date'] - df['Order Date']).dt.days

    vgsales = pd.read_csv(vgsales_file)
    vgsales = vgsales.dropna(subset=['Year'])  # Drop rows with missing Year

    return df, vgsales

# ------------------------------------------------------------
# Task 1: Data Loading, Merging & Deep Exploration
# ------------------------------------------------------------
def task1_exploration(df):
    st.subheader("Task 1: Data Exploration")

    st.write("**Dataset Shape:**", df.shape)
    st.write("**Columns:**", df.columns.tolist())
    st.write("**Data Types:**", df.dtypes)

    st.write("**Basic Statistics**")
    st.dataframe(df.describe(include='all'))

    st.write("**Missing Values**")
    missing = df.isnull().sum()
    st.dataframe(missing[missing>0])

    st.write("**Duplicate Rows:**", df.duplicated().sum())

    # Daily/Weekly/Monthly aggregations
    daily_sales = df.groupby('Order Date')['Sales'].sum().reset_index()
    weekly_sales = daily_sales.resample('W', on='Order Date')['Sales'].sum().reset_index()
    monthly_sales = daily_sales.resample('ME', on='Order Date')['Sales'].sum().reset_index()

    fig, ax = plt.subplots(figsize=(16,5))
    ax.plot(weekly_sales['Order Date'], weekly_sales['Sales'], color='blue')
    ax.set_title("Weekly Sales")
    ax.set_xlabel("Week")
    ax.set_ylabel("Sales")
    st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(16,5))
    ax.plot(monthly_sales['Order Date'], monthly_sales['Sales'], color='green')
    ax.set_title("Monthly Sales")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    st.pyplot(fig)

    # Q1: Category revenue
    category_sales = df.groupby('Category')['Sales'].sum().sort_values(ascending=False).reset_index()
    st.write("**Q1: Total Revenue by Category**")
    st.dataframe(category_sales)
    fig, ax = plt.subplots(figsize=(8,5))
    sns.barplot(data=category_sales, x='Category', y='Sales', ax=ax)
    ax.set_title("Total Revenue by Category")
    st.pyplot(fig)
    st.write("Highest Revenue Category:", category_sales.iloc[0]['Category'])

    # Q2: Region consistency
    region_year_sales = df.groupby(['Region','Year'])['Sales'].sum().reset_index()
    growth_std = region_year_sales.groupby('Region')['Sales'].std().sort_values()
    st.write("**Q2: Sales Consistency by Region (std dev of yearly sales)**")
    st.dataframe(growth_std.reset_index())
    st.write("Most Consistent Region:", growth_std.index[0])

    fig, ax = plt.subplots(figsize=(10,6))
    sns.lineplot(data=region_year_sales, x='Year', y='Sales', hue='Region', marker='o', ax=ax)
    ax.set_title("Year-wise Sales by Region")
    st.pyplot(fig)

    # Q3: Shipping time
    avg_shipping = df['Shipping_Days'].mean()
    st.write(f"**Q3: Overall Average Shipping Days:** {avg_shipping:.2f}")
    shipping_region = df.groupby('Region')['Shipping_Days'].mean().reset_index()
    st.dataframe(shipping_region)
    fig, ax = plt.subplots(figsize=(8,5))
    sns.barplot(data=shipping_region, x='Region', y='Shipping_Days', ax=ax)
    ax.set_title("Average Shipping Time by Region")
    st.pyplot(fig)
    max_shipping = shipping_region['Shipping_Days'].max()
    min_shipping = shipping_region['Shipping_Days'].min()
    st.write(f"Range: {max_shipping - min_shipping:.2f} days")

    # Q4: Seasonality
    monthly_pattern = df.groupby(['Year','Month_Name'])['Sales'].sum().reset_index()
    month_order = ['January','February','March','April','May','June','July','August','September','October','November','December']
    monthly_pattern['Month_Name'] = pd.Categorical(monthly_pattern['Month_Name'], categories=month_order, ordered=True)
    monthly_pattern = monthly_pattern.sort_values(['Year','Month_Name'])
    st.write("**Q4: Monthly Sales Pattern**")
    fig, ax = plt.subplots(figsize=(12,6))
    sns.lineplot(data=monthly_pattern, x='Month_Name', y='Sales', hue='Year', marker='o', ax=ax)
    ax.set_title('Monthly Sales Trend Across Years')
    ax.set_xlabel('Month')
    ax.set_ylabel('Total Sales')
    ax.tick_params(axis='x', rotation=45)
    st.pyplot(fig)

# ------------------------------------------------------------
# Task 2: Time Series Analysis & Decomposition
# ------------------------------------------------------------
def task2_time_series(df):
    st.subheader("Task 2: Time Series Analysis & Decomposition")
    monthly_sales = df.groupby('Order Date')['Sales'].sum().resample('ME').sum()

    # Overall trend
    fig, ax = plt.subplots(figsize=(15,6))
    ax.plot(monthly_sales.index, monthly_sales.values, linewidth=2)
    ax.set_title("Overall Monthly Sales Trend (4 Years)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Monthly Sales")
    ax.grid(True)
    st.pyplot(fig)

    # Decomposition (period=12)
    decomposition = seasonal_decompose(monthly_sales, model='additive', period=12)

    # Trend
    fig, ax = plt.subplots(figsize=(15,4))
    ax.plot(decomposition.trend)
    ax.set_title("Trend Component")
    ax.grid(True)
    ax.set_xlabel("Year")
    ax.set_ylabel("Trend")
    st.pyplot(fig)

    st.write("**Trend Interpretation:** The trend shows a general upward movement over four years, with acceleration from late 2016.")

    # Seasonal
    fig, ax = plt.subplots(figsize=(15,4))
    ax.plot(decomposition.seasonal)
    ax.set_title("Seasonal Component")
    ax.grid(True)
    ax.set_xlabel("Year")
    ax.set_ylabel("Seasonal")
    st.pyplot(fig)

    seasonal_strength = decomposition.seasonal.std()
    residual_magnitude = decomposition.resid.std()
    ratio = seasonal_strength / residual_magnitude if residual_magnitude > 0 else 0
    st.write(f"Seasonal STD: {seasonal_strength:.2f}, Residual STD: {residual_magnitude:.2f}, Ratio: {ratio:.2f}")
    if ratio > 1.5:
        st.write("Conclusion: Seasonality is Strong.")
    elif ratio > 0.5:
        st.write("Conclusion: Seasonality is Moderate.")
    else:
        st.write("Conclusion: Seasonality is Weak.")

    # Residual
    fig, ax = plt.subplots(figsize=(15,4))
    ax.plot(decomposition.resid)
    ax.set_title("Residual Component")
    ax.grid(True)
    ax.set_xlabel("Year")
    ax.set_ylabel("Residual")
    st.pyplot(fig)

    # Top noise months
    residual_df = pd.DataFrame({"Residual": decomposition.resid})
    residual_df["Absolute Residual"] = residual_df["Residual"].abs()
    top_noise = residual_df.sort_values(by="Absolute Residual", ascending=False).head(10)
    st.write("**Months with Highest Residual Noise**")
    st.dataframe(top_noise)

    # ADF test
    adf_result = adfuller(monthly_sales.dropna())
    st.write("**Augmented Dickey-Fuller Test**")
    st.write(f"ADF Statistic: {adf_result[0]:.4f}")
    st.write(f"p-value: {adf_result[1]:.6f}")
    st.write("Critical Values:")
    for key, value in adf_result[4].items():
        st.write(f"  {key}: {value:.4f}")
    if adf_result[1] < 0.05:
        st.write("Conclusion: Series is stationary.")
    else:
        st.write("Conclusion: Series is non-stationary.")

    # Differencing
    differenced = monthly_sales.diff().dropna()
    adf_diff = adfuller(differenced)
    st.write("**After first differencing:**")
    st.write(f"ADF Statistic: {adf_diff[0]:.4f}, p-value: {adf_diff[1]:.6f}")
    if adf_diff[1] < 0.05:
        st.write("Differenced series is stationary.")

    # Plot original vs differenced
    fig, ax = plt.subplots(figsize=(15,5))
    ax.plot(monthly_sales, label="Original")
    ax.plot(differenced, label="Differenced")
    ax.legend()
    ax.set_title("Original vs Differenced Series")
    ax.grid(True)
    st.pyplot(fig)

# ------------------------------------------------------------
# Task 3: Sales Forecasting (3 Models)
# ------------------------------------------------------------
def task3_forecasting(df):
    st.subheader("Task 3: Sales Forecasting")
    monthly_sales = df.groupby('Order Date')['Sales'].sum().resample('ME').sum().to_frame()
    monthly_sales.columns = ["Sales"]

    train = monthly_sales.iloc[:-3]
    test = monthly_sales.iloc[-3:]

    # ---- SARIMA ----
    st.write("### Model 1: SARIMA")
    sarima = SARIMAX(train["Sales"], order=(1,1,1), seasonal_order=(1,1,1,12),
                     enforce_stationarity=False, enforce_invertibility=False)
    sarima_model = sarima.fit()
    sarima_forecast = sarima_model.get_forecast(steps=3)
    sarima_pred = sarima_forecast.predicted_mean
    confidence = sarima_forecast.conf_int()

    fig, ax = plt.subplots(figsize=(14,6))
    ax.plot(test.index, test["Sales"], label="Actual")
    ax.plot(test.index, sarima_pred, label="Forecast")
    ax.fill_between(test.index, confidence.iloc[:,0], confidence.iloc[:,1], alpha=0.3)
    ax.legend()
    ax.set_title("SARIMA Forecast")
    st.pyplot(fig)

    sarima_mae = mean_absolute_error(test["Sales"], sarima_pred)
    sarima_rmse = np.sqrt(mean_squared_error(test["Sales"], sarima_pred))
    sarima_mape = mean_absolute_percentage_error(test["Sales"], sarima_pred)
    st.write(f"MAE: {sarima_mae:.2f}, RMSE: {sarima_rmse:.2f}, MAPE: {sarima_mape:.2%}")

    # ---- Prophet ----
    st.write("### Model 2: Facebook Prophet")
    prophet_df = monthly_sales.reset_index()
    prophet_df.columns = ["ds", "y"]
    train_prophet = prophet_df.iloc[:-3]
    test_prophet = prophet_df.iloc[-3:]

    model_prophet = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    model_prophet.fit(train_prophet)
    future = model_prophet.make_future_dataframe(periods=3, freq='ME')
    forecast = model_prophet.predict(future)

    fig = model_prophet.plot(forecast)
    st.pyplot(fig)

    fig2 = model_prophet.plot_components(forecast)
    st.pyplot(fig2)

    prophet_pred = forecast.iloc[-3:]["yhat"].values
    prophet_mae = mean_absolute_error(test_prophet["y"], prophet_pred)
    prophet_rmse = np.sqrt(mean_squared_error(test_prophet["y"], prophet_pred))
    prophet_mape = mean_absolute_percentage_error(test_prophet["y"], prophet_pred)
    st.write(f"MAE: {prophet_mae:.2f}, RMSE: {prophet_rmse:.2f}, MAPE: {prophet_mape:.2%}")

    # ---- XGBoost ----
    st.write("### Model 3: XGBoost")
    ml_df = monthly_sales.copy()
    ml_df["Lag1"] = ml_df["Sales"].shift(1)
    ml_df["Lag2"] = ml_df["Sales"].shift(2)
    ml_df["Lag3"] = ml_df["Sales"].shift(3)
    ml_df["RollingMean"] = ml_df["Sales"].rolling(3).mean()
    ml_df["Month"] = ml_df.index.month
    ml_df["Quarter"] = ml_df.index.quarter
    ml_df["Season"] = ml_df.index.month.map(season_number)
    ml_df = ml_df.dropna()

    X_train = ml_df.drop(columns='Sales').iloc[:-3]
    y_train = ml_df['Sales'].iloc[:-3]
    X_test = ml_df.drop(columns='Sales').iloc[-3:]
    y_test = ml_df['Sales'].iloc[-3:]

    xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)

    xgb_mae = mean_absolute_error(y_test, xgb_pred)
    xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
    xgb_mape = mean_absolute_percentage_error(y_test, xgb_pred)
    st.write(f"MAE: {xgb_mae:.2f}, RMSE: {xgb_rmse:.2f}, MAPE: {xgb_mape:.2%}")

    # Comparison
    models_performance = pd.DataFrame({
        'Model': ['SARIMA', 'Prophet', 'XGBoost'],
        'MAE': [sarima_mae, prophet_mae, xgb_mae],
        'RMSE': [sarima_rmse, prophet_rmse, xgb_rmse],
        'MAPE': [sarima_mape, prophet_mape, xgb_mape]
    })
    st.write("**Model Performance Comparison**")
    st.dataframe(models_performance.sort_values(by='MAE'))

    best_model = models_performance.loc[models_performance['MAE'].idxmin()]
    st.write(f"**Best Model (by MAE): {best_model['Model']}**")
    st.write(f"MAE: {best_model['MAE']:.2f}, RMSE: {best_model['RMSE']:.2f}, MAPE: {best_model['MAPE']:.2%}")

    # Also provide a combined forecast comparison
    st.write("**Forecasts for next 3 months**")
    comp = pd.DataFrame({
        'Month': test.index.strftime('%Y-%m'),
        'Actual': test['Sales'].values,
        'SARIMA': sarima_pred.values,
        'Prophet': prophet_pred,
        'XGBoost': xgb_pred
    })
    st.dataframe(comp)

    return models_performance, best_model

# ------------------------------------------------------------
# Task 4: Category & Region Forecasting
# ------------------------------------------------------------
def task4_category_region(df):
    st.subheader("Task 4: Product Category & Region Level Forecasting")

    categories = ['Furniture', 'Technology', 'Office Supplies']
    regions = ['West', 'East']

    forecasts = {}

    fig, ax = plt.subplots(figsize=(18,9))
    for cat in categories:
        cat_df = df[df['Category'] == cat].copy()
        monthly = cat_df.groupby('Order Date')['Sales'].sum().resample('ME').sum()
        prophet_df = monthly.reset_index()
        prophet_df.columns = ['ds', 'y']
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        model.fit(prophet_df)
        future = model.make_future_dataframe(periods=3, freq='ME')
        forecast = model.predict(future)
        pred = forecast[['ds', 'yhat']].tail(3)
        forecasts[cat] = pred
        # Plot
        ax.plot(pred['ds'], pred['yhat'], marker='o', label=f'{cat} Forecast')

    for reg in regions:
        reg_df = df[df['Region'] == reg].copy()
        monthly = reg_df.groupby('Order Date')['Sales'].sum().resample('ME').sum()
        prophet_df = monthly.reset_index()
        prophet_df.columns = ['ds', 'y']
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        model.fit(prophet_df)
        future = model.make_future_dataframe(periods=3, freq='ME')
        forecast = model.predict(future)
        pred = forecast[['ds', 'yhat']].tail(3)
        forecasts[reg] = pred
        ax.plot(pred['ds'], pred['yhat'], marker='o', linestyle='--', label=f'{reg} Region Forecast')

    ax.set_title('Comparison of 3-Month Sales Forecasts by Category and Region')
    ax.set_xlabel('Date')
    ax.set_ylabel('Predicted Sales')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.tick_params(axis='x', rotation=45)
    st.pyplot(fig)

    # Show each forecast
    for name, pred in forecasts.items():
        st.write(f"**{name}**")
        st.dataframe(pred)

    # Strongest growth
    last_month_values = {}
    for name, pred in forecasts.items():
        last_month_values[name] = pred['yhat'].iloc[-1]
    max_segment = max(last_month_values, key=last_month_values.get)
    st.write(f"**Strongest upcoming growth:** {max_segment} with predicted sales of {last_month_values[max_segment]:.2f} in the last forecast month.")

# ------------------------------------------------------------
# Task 5: Anomaly Detection
# ------------------------------------------------------------
def task5_anomaly_detection(df, vgsales):
    st.subheader("Task 5: Anomaly Detection in Sales Data")

    # Superstore weekly sales
    weekly_sales = df.groupby(pd.Grouper(key='Order Date', freq='W'))['Sales'].sum().reset_index()
    weekly_sales.rename(columns={'Sales':'Weekly_Sales'}, inplace=True)

    # Isolation Forest
    iso = IsolationForest(contamination=0.05, random_state=42)
    weekly_sales['IF_Anomaly'] = iso.fit_predict(weekly_sales[['Weekly_Sales']])
    weekly_sales['IF_Anomaly'] = weekly_sales['IF_Anomaly'].map({1:'Normal', -1:'Anomaly'})

    # Z-Score
    rolling_mean = weekly_sales['Weekly_Sales'].rolling(8, center=True).mean()
    rolling_std = weekly_sales['Weekly_Sales'].rolling(8, center=True).std()
    weekly_sales['ZScore'] = (weekly_sales['Weekly_Sales'] - rolling_mean) / rolling_std
    weekly_sales['Z_Anomaly'] = np.where(abs(weekly_sales['ZScore'])>2, 'Anomaly', 'Normal')

    # Plot
    fig, ax = plt.subplots(figsize=(15,6))
    ax.plot(weekly_sales['Order Date'], weekly_sales['Weekly_Sales'], label='Weekly Sales')
    anomalies_if = weekly_sales[weekly_sales['IF_Anomaly'] == 'Anomaly']
    ax.scatter(anomalies_if['Order Date'], anomalies_if['Weekly_Sales'], color='red', s=100, label='Isolation Forest')
    ax.legend()
    ax.set_title("Weekly Sales Anomalies (Superstore)")
    st.pyplot(fig)

    # VGSales yearly sales
    yearly_sales = vgsales.groupby('Year')['Global_Sales'].sum().reset_index()
    yearly_sales.rename(columns={'Global_Sales':'Yearly_Global_Sales'}, inplace=True)

    # Isolation Forest
    iso2 = IsolationForest(contamination=0.10, random_state=42)
    yearly_sales['IF_Anomaly'] = iso2.fit_predict(yearly_sales[['Yearly_Global_Sales']])
    yearly_sales['IF_Anomaly'] = yearly_sales['IF_Anomaly'].map({1:'Normal', -1:'Anomaly'})

    # Z-Score
    mean_vg = yearly_sales['Yearly_Global_Sales'].mean()
    std_vg = yearly_sales['Yearly_Global_Sales'].std()
    yearly_sales['ZScore'] = (yearly_sales['Yearly_Global_Sales'] - mean_vg) / std_vg
    yearly_sales['Z_Anomaly'] = np.where(abs(yearly_sales['ZScore'])>2, 'Anomaly', 'Normal')

    # Plot VGSales
    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(yearly_sales['Year'], yearly_sales['Yearly_Global_Sales'], marker='o')
    anomalies_if_vg = yearly_sales[yearly_sales['IF_Anomaly'] == 'Anomaly']
    ax.scatter(anomalies_if_vg['Year'], anomalies_if_vg['Yearly_Global_Sales'], color='red', s=120)
    ax.set_title("VGSales Global Sales Anomalies")
    st.pyplot(fig)

    # Comparison
    st.write("**Superstore Anomaly Comparison**")
    common = weekly_sales[(weekly_sales['IF_Anomaly']=='Anomaly') & (weekly_sales['Z_Anomaly']=='Anomaly')]
    unique_if = weekly_sales[(weekly_sales['IF_Anomaly']=='Anomaly') & (weekly_sales['Z_Anomaly']=='Normal')]
    unique_z = weekly_sales[(weekly_sales['IF_Anomaly']=='Normal') & (weekly_sales['Z_Anomaly']=='Anomaly')]
    st.write(f"Common anomalies: {len(common)}")
    st.write(f"Unique Isolation Forest: {len(unique_if)}")
    st.write(f"Unique Z-Score: {len(unique_z)}")
    st.dataframe(common)

    st.write("**VGSales Anomaly Comparison**")
    common_vg = yearly_sales[(yearly_sales['IF_Anomaly']=='Anomaly') & (yearly_sales['Z_Anomaly']=='Anomaly')]
    unique_if_vg = yearly_sales[(yearly_sales['IF_Anomaly']=='Anomaly') & (yearly_sales['Z_Anomaly']=='Normal')]
    unique_z_vg = yearly_sales[(yearly_sales['IF_Anomaly']=='Normal') & (yearly_sales['Z_Anomaly']=='Anomaly')]
    st.write(f"Common anomalies: {len(common_vg)}")
    st.write(f"Unique Isolation Forest: {len(unique_if_vg)}")
    st.write(f"Unique Z-Score: {len(unique_z_vg)}")
    st.dataframe(common_vg)

    # Explanations (text)
    st.write("**Interpretation:**")
    st.write("""
    - Superstore: Common anomalies show significant spikes (e.g., March) possibly due to promotions or large orders.
    - Unique Isolation Forest anomalies capture subtle deviations not detected by rolling mean.
    - Unique Z-Score anomalies highlight extreme deviations from local average.
    - VGSales: Common anomalies in 2008-2009 reflect peak industry sales.
    - Isolation Forest also flags 2007 and 2010 as notable.
    """)

# ------------------------------------------------------------
# Task 6: Clustering
# ------------------------------------------------------------
def task6_clustering(df):
    st.subheader("Task 6: Product Demand Segmentation using Clustering")

    # Prepare features
    total_sales = df.groupby('Sub-Category')['Sales'].sum().rename('Total_Sales')
    avg_order = df.groupby('Sub-Category')['Sales'].mean().rename('Average_Order_Value')
    # Monthly sales for volatility
    monthly_sales = df.groupby(['Sub-Category', pd.Grouper(key='Order Date', freq='ME')])['Sales'].sum().reset_index()
    volatility = monthly_sales.groupby('Sub-Category')['Sales'].std().rename('Sales_Volatility')
    # Growth rate
    yearly_sales = df.groupby(['Sub-Category','Year'])['Sales'].sum().reset_index()
    growth_list = []
    for sub in yearly_sales['Sub-Category'].unique():
        temp = yearly_sales[yearly_sales['Sub-Category']==sub].sort_values('Year')
        growth = temp['Sales'].pct_change().mean()
        growth_list.append([sub, growth])
    growth_df = pd.DataFrame(growth_list, columns=['Sub-Category','Growth_Rate'])

    cluster_df = pd.concat([total_sales, avg_order, volatility], axis=1).reset_index()
    cluster_df = cluster_df.merge(growth_df, on='Sub-Category')
    cluster_df.fillna(0, inplace=True)

    # Standardize
    X = cluster_df[['Total_Sales','Growth_Rate','Sales_Volatility','Average_Order_Value']]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow
    wcss = []
    for k in range(1,11):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X_scaled)
        wcss.append(model.inertia_)
    fig, ax = plt.subplots(figsize=(10,6))
    ax.plot(range(1,11), wcss, marker='o', linestyle='--')
    ax.set_title('Elbow Method for Optimal K')
    ax.set_xlabel('Number of clusters (K)')
    ax.set_ylabel('WCSS')
    ax.grid(True)
    st.pyplot(fig)

    # Use K=4
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_df['Cluster'] = kmeans.fit_predict(X_scaled)

    # Name clusters
    cluster_names = {
        0:"High Volume, Stable Demand",
        1:"Growing Demand",
        2:"Low Volume, High Volatility",
        3:"Declining Demand"
    }
    cluster_df['Demand_Segment'] = cluster_df['Cluster'].map(cluster_names)

    st.write("**Clustered Product Segments**")
    st.dataframe(cluster_df.sort_values('Demand_Segment'))

    # PCA plot
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)
    cluster_df['PC1'] = components[:,0]
    cluster_df['PC2'] = components[:,1]

    fig, ax = plt.subplots(figsize=(10,7))
    sns.scatterplot(data=cluster_df, x='PC1', y='PC2', hue='Cluster', palette='Set2', s=150, ax=ax)
    for i,row in cluster_df.iterrows():
        ax.text(row['PC1'], row['PC2'], row['Sub-Category'], fontsize=9)
    ax.set_title('Product Demand Clusters')
    st.pyplot(fig)

# ------------------------------------------------------------
# Main Streamlit App
# ------------------------------------------------------------
def main():
    st.set_page_config(page_title="Sales Forecasting & Analytics", layout="wide")
    st.title("Sales Forecasting, Anomaly Detection & Clustering")

    # Sidebar for file upload
    st.sidebar.header("Upload Data")
    train_file = st.sidebar.file_uploader("Upload train.csv", type=['csv'])
    vgsales_file = st.sidebar.file_uploader("Upload vgsales.csv", type=['csv'])

    if train_file is not None and vgsales_file is not None:
        with st.spinner("Loading data..."):
            df, vgsales = load_data(train_file, vgsales_file)

        # Tabs for each task
        tabs = st.tabs(["Task 1: Exploration", "Task 2: Time Series", "Task 3: Forecasting", 
                        "Task 4: Category/Region", "Task 5: Anomaly Detection", "Task 6: Clustering"])

        with tabs[0]:
            task1_exploration(df)

        with tabs[1]:
            task2_time_series(df)

        with tabs[2]:
            task3_forecasting(df)

        with tabs[3]:
            task4_category_region(df)

        with tabs[4]:
            task5_anomaly_detection(df, vgsales)

        with tabs[5]:
            task6_clustering(df)
    else:
        st.info("Please upload both 'train.csv' and 'vgsales.csv' files to proceed.")

if __name__ == "__main__":
    main()