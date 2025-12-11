
# UIP Dashboard 

# This app visualises results from the UIP project for each currency

# - FX spot rates
# - Interest rates
# - FX returns, IRDs, carry returns
# - UIP regressions and cumulative carry trade performance

# Data is generated in the main Jupyter notebook.

#%% Imported libraries
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import statsmodels.api as sm

#%% 1. Set page configuration 
st.set_page_config(
    page_title="UIP FX Dashboard",
    page_icon="💱",
    layout="wide"
)
#%% 2. Load data

@st.cache_data
def load_data(fx_file, rate_file):
    # load monthly FX + interest rates
    fx = pd.read_csv(fx_file, index_col = 0)
    rates = pd.read_csv(rate_file, index_col = 0)

    fx.index = pd.to_datetime(fx.index)
    rates.index = pd.to_datetime(rates.index)

    return fx, rates


fx_monthly, rates_monthly = load_data("fx_monthly.csv", "rates_monthly.csv")

#%% UIP functions 

pair_currency = {
    "EUR/USD": "EUR_rate", # Eurozone
    "GBP/USD": "UK_rate", # UK
    "AUD/USD": "AU_rate", # Australia
    "JPY/USD": "JP_rate", # Japan
    "CHF/USD": "CH_rate", # Switzerland
    "CAD/USD": "CA_rate" # Canada 
}


def construct_ird(rates_monthly, pair_currency, domestic = "US_rate"):
    """
    Construct interest-rate differentials for each currency pair.
    IRD = i_domestic - i_foreign
    """
    ird = pd.DataFrame(index = rates_monthly.index)

    for pair, foreign_rate_col in pair_currency.items():
        ird[f"{pair}_IRD"] = rates_monthly[domestic] - rates_monthly[foreign_rate_col]

    return ird


def construct_fx_return(fx_monthly):
    """
    Construct one-month-ahead FX log returns for each currency pair.
    RET = log(S_(t+1)) - log(S_t)
    """
    fx_ret = pd.DataFrame(index = fx_monthly.index)

    for pair in fx_monthly.columns:
        fx_ret[f"{pair}_RET"] = np.log(fx_monthly[pair]).shift(-1) - np.log(fx_monthly[pair])

    return fx_ret


def construct_carry_returns(ird, fx_ret, pair_currency):
    """
    Construct carry-trade returns for each currency pair
    Carry = FX return + IRD
    where: 
    IRD = i_domestic - i_foreign
    FX return = log(S_(t+1)) - log(S_t)
    If UIP holds exactly, we would expect to be approximately the carry trade return to be 0
    """
    carry = pd.DataFrame(index = ird.index)

    for pair in pair_currency.keys():
        ird_col = f"{pair}_IRD"
        ret_col = f"{pair}_RET"
        carry[f"{pair}_CARRY"] = fx_ret[ret_col] + ird[ird_col]

    return carry


def build_uip_dataset(fx_monthly, rates_monthly, pair_currency, domestic="US_rate"):
    """
    Build the final UIP dataset containing IRD, FX returns, and carry-trade returns.
    """
    ird = construct_ird(rates_monthly, pair_currency, domestic)
    fx_ret = construct_fx_return(fx_monthly)
    carry = construct_carry_returns(ird, fx_ret, pair_currency)

    uip_data = pd.concat([ird, fx_ret, carry], axis = 1).dropna(axis = 0)

    return {
        "ird": ird,
        "fx_ret": fx_ret,
        "carry": carry,
        "uip": uip_data}


uip = build_uip_dataset(fx_monthly, rates_monthly, pair_currency)

def build_pair_panel(pair, fx_monthly, rates_monthly, pair_currency, ird, fx_ret, carry):
    """
    Build panel for each selected FX pair (spot XRs, domestics and foreign interest rates, 
    IRD, FX returns, and carry-trade returns)
    """
    # panel for one FX pair
    df = pd.DataFrame(index = fx_monthly.index)

    # spot XR & interest rates
    df["spot"] = fx_monthly[pair]
    df["US_rate"] = rates_monthly["US_rate"]
    df["foreign_rate"] = rates_monthly[pair_currency[pair]]

    # IRD, FX returns, carry
    df["IRD"] = ird[f"{pair}_IRD"]
    df["RET"] = fx_ret[f"{pair}_RET"]
    df["CARRY"] = carry[f"{pair}_CARRY"]

    return df

#%% 3. Plots
# Line Charts
def plot_line_chart(df, title, yaxis_title):
    """
    line charts using Plotly 
    """
    fig = px.line(df, title = title)
    fig.update_layout(
        template = "plotly_white",
        xaxis_title = " ",
        yaxis_title = yaxis_title)
    
    return fig

# Violin Plots
def violin_plot(df, title, yaxis_title):
    """
    Violin plot using Plotly 
    """
    fig = px.violin(df, title = title)
    fig.update_layout(
        template = "plotly_white",
        xaxis_title = " ",
        yaxis_title = yaxis_title
    )
    return fig

# Correlation Heatmap
def correlation_heatmap(df, title):
    """
    Correlation heatmap using Plotly
    """
    corr = df.corr()

    fig = px.imshow(
        corr.round(3),
        text_auto = True,
        aspect = "auto",
        title = title)

    return fig

# Scatter plot
def uip_scatter_plot(uip_data, pair):
    """
    Scatter plot of FX returns vs IRD with:
    - OLS fitted line (empirical UIP)
    - Theoretical UIP line (beta = 1, alpha = 0)
    Shows how closely exchange-rate movements align with UIP predictions
    """
    ird_col = f"{pair}_IRD"
    ret_col = f"{pair}_RET"

    df = uip_data[[ird_col, ret_col]]

    # OLS trendline
    fig = px.scatter(
        df,
        x=ird_col,
        y=ret_col,
        trendline="ols",
        title=f"UIP Scatter Plot: {pair}",
        labels={
            ird_col: "Interest Rate Differential (IRD)",
            ret_col: "FX Return "
        })

    # Theoretical UIP line: y = x
    x_vals = [df[ird_col].min(), df[ird_col].max()]
    fig.add_scatter(
        x = x_vals,
        y = x_vals,
        mode = "lines",
        name = "UIP Line",
        line_dash = "dash" 
    )

    fig.update_layout(template = "plotly_white")
    
    return fig

# Cumulative Carry-Trade Returns plot
def cumulative_carry_plot(uip_data, pair):
    """
    Cumulative carry-trade return plot
    """
    carry_col = f"{pair}_CARRY"

    df = uip_data[[carry_col]].copy()
    df["cumulative"] = (1 + df[carry_col]).cumprod() - 1

    fig = px.line(
        df,
        y = "cumulative",
        title = f"Cumulative Carry-Trade Return: {pair}",
        labels = {"cumulative": "Cumulative Return", "index": " "}
    )

    fig.update_layout(template = "plotly_white")
    
    return fig

#%% Regression 

def uip_regression(uip_data, pair):
    """
    Run UIP regression for a given currency pair.
    Regression: RET = alpha + beta * IRD + error

    Returns:
    - Intercept (alpha)
    - Slope coefficient (beta)
    - p-values (alpha & beta)
    - R-squared
    - Total number of observations
    """

    # Column names for the interest rate differential (x) and returns (y)
    x_col = f"{pair}_IRD"
    y_col = f"{pair}_RET"
    
    # Independent and dependent variables
    x = uip_data[x_col]
    y = uip_data[y_col]

    # Add constant (Intercept)
    x = sm.add_constant(x)

    # Fit model
    model = sm.OLS(y, x).fit()

    return {
        "pair": pair,
        "alpha": model.params["const"],
        "beta": model.params[x_col],
        "alpha_pvalue": model.pvalues["const"],
        "beta_pvalue": model.pvalues[x_col],
        "r_squared": model.rsquared,
        "nbr_obs": int(model.nobs)
    }

#%% 4. Sidebar Controls

# Sidebar
st.sidebar.title("📌 Select")

# View 
view = st.sidebar.radio("👁️ View", ["📘 Description", "📊 Regression"])

# Currency selector
pairs = list(pair_currency.keys())
selected_pair = st.sidebar.selectbox("💱 Currency pair", pairs)

#%% Date selector ( I used ChatGPT to help me with both the selection and filtering)
date_min = fx_monthly.index.min()
date_max = fx_monthly.index.max()

start_date, end_date = st.sidebar.slider(
    "⏱️ Date range",
    min_value=date_min.to_pydatetime(),
    max_value=date_max.to_pydatetime(),
    value=(date_min.to_pydatetime(), date_max.to_pydatetime()))

# Date filters
fx_filtered = fx_monthly.loc[start_date:end_date]
rates_filtered = rates_monthly.loc[start_date:end_date]
ird_filtered = uip["ird"].loc[start_date:end_date]
fx_returns_filtered = uip["fx_ret"].loc[start_date:end_date]
carry_filtered = uip["carry"].loc[start_date:end_date]


pair_df = build_pair_panel(selected_pair, fx_filtered, rates_filtered, 
                           pair_currency, ird_filtered,fx_returns_filtered, 
                           carry_filtered)

#%% 5. Title

st.title("💱 Uncovered Interest Parity (UIP) Dashboard")
st.markdown(
    f"""
- USD is the **domestic currency**  
- You're currently viewing **{selected_pair}**
""" )


#%% 6. View: Description


if view == "📘 Description":

    st.subheader(" What is Uncovered Interest Rate Parity (UIP)?")
    st.markdown(
        """
Uncovered Interest Rate Parity (UIP) links **interest-rate differentials** to the **expected change in the exchange rate**:

Expected exchange rate change = US interest rate – Foreign interest rate


If UIP holds:

- Currencies with **higher interest rates** should be expected to **depreciate** 
- Currencies with **lower interest rates** should be expected to **appreciate**  

In reality, this often **doesn't happen**, which is why strategies like the **carry trade** can be profitable. 
        """
    )
    
    # Set video
    st.video("https://www.youtube.com/watch?v=X1wWTL7mqZo")


    st.subheader("Data")
    st.dataframe(pair_df)

    # FX Spot rate plot
    st.subheader("Spot exchange rate")
    st.plotly_chart(
        plot_line_chart(
            pair_df[["spot"]],
            f"{selected_pair} Spot Rate",
            "Spot"),
        
        use_container_width = True) 

    # Short-term Interest Rates plot
    st.subheader("Short-term interest rates")
    st.plotly_chart(
        plot_line_chart(
            pair_df[["US_rate", "foreign_rate"]],
            "3-Month Interest Rates",
            "Rate"),
        
        use_container_width = True) 
    
    # Returns and IRD plot
    st.subheader("FX returns and IRD")
    st.plotly_chart(
        plot_line_chart(
            pair_df[["RET", "IRD"]],
            "FX Return and IRD",
            "Value"),
        
        use_container_width = True) 

    # Summary statistics
    st.subheader("Summary statistics")
    st.table(
        pair_df[["spot", "US_rate", "foreign_rate", "IRD", "RET", "CARRY"]]
        .describe()
        .round(3))

    # Violin plots
    st.subheader("Violin plots")

    st.plotly_chart(
        violin_plot(pair_df[["RET"]], f"{selected_pair} Returns", "Log return"),
        use_container_width = True)

    st.plotly_chart(
        violin_plot(pair_df[["IRD"]], f"{selected_pair} IRD", "IRD"),
        use_container_width = True)
    
    # Correlation Heatmap
    st.subheader("Cross-Currency Correlation: FX Monthly Returns")
    st.plotly_chart(
        correlation_heatmap(uip["fx_ret"], "FX Returns Correlation Matrix"),
        use_container_width = True)
    

#%% 7. View: Regression


elif view == "📊 Regression":

    st.subheader(f"UIP Regression: {selected_pair}")

    uip_data_filtered = uip["uip"].loc[start_date:end_date]

    # Run UIP regression 
    reg = uip_regression(uip_data_filtered, selected_pair)

    # Scatter Plot 
    scatter_fig = uip_scatter_plot(uip_data_filtered, selected_pair)
    st.plotly_chart(scatter_fig, 
                    use_container_width = True)

    # Regression summary table 
    summary = pd.DataFrame(
        {"estimates": [reg["alpha"], reg["beta"], reg["r_squared"], reg["nbr_obs"]],
         "p-value": [reg["alpha_pvalue"], reg["beta_pvalue"], None, None]},
        
        index=["alpha", "beta", "R squared", "N"])

    st.table(summary.round(3))

    # Cumulative carry return 
    st.subheader("Cumulative Carry-Trade Return")
    carry_fig = cumulative_carry_plot(uip_data_filtered, selected_pair)
    st.plotly_chart(carry_fig, 
                    use_container_width = True)
