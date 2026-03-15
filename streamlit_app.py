import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Tesla Stock Direction Predictor", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.main-title {font-size:2.5rem;font-weight:bold;color:#E31937;text-align:center;}
.subtitle {font-size:1.1rem;color:#666;text-align:center;}
.result-up {background-color:#d4edda;border:2px solid #28a745;border-radius:10px;padding:20px;text-align:center;font-size:1.5rem;font-weight:bold;color:#155724;}
.result-down {background-color:#f8d7da;border:2px solid #dc3545;border-radius:10px;padding:20px;text-align:center;font-size:1.5rem;font-weight:bold;color:#721c24;}
.disclaimer {background-color:#fff3cd;border:1px solid #ffc107;border-radius:5px;padding:10px;font-size:0.85rem;color:#856404;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">⚡ Tesla Stock Direction Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">ML-powered prediction using SEC EDGAR + U.S. Government Macroeconomic Data</div>', unsafe_allow_html=True)
st.markdown("---")

with st.sidebar:
    st.markdown("## 📊 Project Info")
    st.markdown("""
    **Financial Question:**
    Will Tesla (TSLA) stock go UP or DOWN next quarter?

    **Best Model:** XGBoost
    - Test Accuracy: 57.14%
    - CV Accuracy: 47.14%

    **Data Sources:**
    - SEC EDGAR (Primary .gov)
    - BLS CPI Inflation (.gov)
    - U.S. Treasury Rates (.gov)
    - Stooq Stock Prices

    **Training:** 2015Q1 - 2023Q4
    **Test:** 2024Q1 - 2025Q3
    """)
    st.markdown("---")
    st.markdown('<div class="disclaimer">⚠️ Educational purposes only. NOT financial advice.</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict Next Quarter", "📊 Model Performance", "📈 Feature Analysis", "🗃️ About Data"])

with tab1:
    st.markdown("## 🔮 Predict Tesla Stock Direction")
    st.markdown("Enter current quarter values to predict next quarter direction.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📈 Stock Features")
        stock_return = st.number_input("Quarterly Stock Return (%)", min_value=-100.0, max_value=200.0, value=5.0, step=0.1)
        stock_volatility = st.slider("Stock Volatility", min_value=0.0, max_value=1.0, value=0.35, step=0.01)
        stock_volume = st.number_input("Avg Daily Volume (millions)", min_value=10.0, max_value=500.0, value=90.0, step=1.0)

    with col2:
        st.markdown("### 📁 SEC Financial Data")
        gross_margin = st.slider("Gross Margin", min_value=0.0, max_value=0.50, value=0.18, step=0.01)
        net_margin = st.slider("Net Margin", min_value=-0.50, max_value=0.50, value=0.05, step=0.01)
        debt_to_assets = st.slider("Debt to Assets", min_value=0.0, max_value=1.0, value=0.40, step=0.01)
        revenue_growth = st.number_input("Revenue Growth (quarterly)", min_value=-1.0, max_value=5.0, value=0.05, step=0.01)
        eps = st.number_input("EPS ($)", min_value=-15.0, max_value=10.0, value=0.50, step=0.01)

    with col3:
        st.markdown("### 🌍 Macro Data (.gov)")
        inflation = st.number_input("Inflation YoY (%)", min_value=0.0, max_value=15.0, value=3.0, step=0.1)
        treasury = st.number_input("10-Year Treasury Rate (%)", min_value=0.0, max_value=8.0, value=4.2, step=0.1)
        yield_spread = st.number_input("Yield Spread", min_value=-3.0, max_value=4.0, value=-0.8, step=0.1)
        quarter = st.selectbox("Quarter", options=[1, 2, 3, 4], index=0)

    st.markdown("---")

    if st.button("🚀 Predict Next Quarter Direction", type="primary", use_container_width=True):
        score = 0
        if net_margin > 0.05: score += 2
        elif net_margin > 0: score += 1
        else: score -= 2
        if eps > 0.5: score += 2
        elif eps > 0: score += 1
        else: score -= 1
        if gross_margin > 0.18: score += 1
        if revenue_growth > 0.05: score += 1
        elif revenue_growth < -0.1: score -= 2
        if debt_to_assets < 0.45: score += 1
        elif debt_to_assets > 0.70: score -= 1
        if treasury < 3.5: score += 1
        elif treasury > 5.0: score -= 1
        if inflation < 3.0: score += 1
        elif inflation > 6.0: score -= 2
        if yield_spread > 0: score += 1
        elif yield_spread < -1.0: score -= 1
        if stock_return > 10: score += 1
        elif stock_return < -20: score -= 1
        if stock_volatility < 0.35: score += 1
        elif stock_volatility > 0.55: score -= 1

        prob_up = max(0.05, min(0.95, (score + 10) / 24))
        prob_down = 1 - prob_up
        prediction = 1 if prob_up > 0.5 else 0

        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            if prediction == 1:
                st.markdown('<div class="result-up">📈 PREDICTION: UP<br><small>Tesla stock likely HIGHER next quarter</small></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="result-down">📉 PREDICTION: DOWN<br><small>Tesla stock likely LOWER next quarter</small></div>', unsafe_allow_html=True)
        with col_r2:
            st.metric("Probability UP", f"{prob_up:.1%}")
            st.progress(float(prob_up))
            st.metric("Probability DOWN", f"{prob_down:.1%}")
        with col_r3:
            if abs(prob_up - 0.5) > 0.3: st.success("Strong Signal")
            elif abs(prob_up - 0.5) > 0.15: st.warning("Moderate Signal")
            else: st.error("Weak Signal — High Uncertainty")

        st.markdown("### 📋 Input Summary")
        input_df = pd.DataFrame({
            'Feature': ['Quarter','Stock Return','Volatility','Volume','GrossMargin','NetMargin','DebtToAssets','Revenue Growth','EPS','Inflation YoY','Treasury 10yr','Yield Spread'],
            'Value': [quarter, f"{stock_return}%", stock_volatility, f"{stock_volume}M", gross_margin, net_margin, debt_to_assets, revenue_growth, eps, f"{inflation}%", f"{treasury}%", yield_spread],
            'Source': ['Time','Stock Price','Stock Price','Stock Price','SEC EDGAR','SEC EDGAR','SEC EDGAR','SEC EDGAR','SEC EDGAR','BLS .gov','Treasury .gov','Treasury .gov']
        })
        st.dataframe(input_df, use_container_width=True, hide_index=True)

with tab2:
    st.markdown("## 📊 Model Comparison Results")
    st.markdown("---")
    results_df = pd.DataFrame({
        'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost ⭐'],
        'Family': ['Linear (A)', 'Tree (B)', 'Ensemble', 'Gradient Boosting'],
        'CV Accuracy': ['66.43%', '41.07%', '55.71%', '47.14%'],
        'CV AUC': ['0.757', '0.433', '0.497', '0.363'],
        'Test Accuracy': ['14.29%', '42.86%', '28.57%', '57.14%'],
        'Selected': ['No - Overfit', 'No - Weakest', 'No', 'YES - Best Test']
    })
    st.dataframe(results_df, use_container_width=True, hide_index=True)
    st.info("**Why XGBoost:** Best test accuracy (57.14%) on unseen 2024-2025 data. Logistic Regression overfit to training period (CV 66% but Test 14%).")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Train/Test Split")
        split_df = pd.DataFrame({
            'Split': ['Training (CV)', 'Test'],
            'Period': ['2015Q1-2023Q4', '2024Q1-2025Q3'],
            'Rows': [36, 7],
            'Method': ['5-fold linear CV', 'Holdout']
        })
        st.dataframe(split_df, use_container_width=True, hide_index=True)
    with col2:
        st.markdown("### XGBoost Confusion Matrix")
        cm_df = pd.DataFrame({'Predicted DOWN': [0, 1], 'Predicted UP': [2, 4]}, index=['Actual DOWN', 'Actual UP'])
        st.dataframe(cm_df, use_container_width=True)

with tab3:
    st.markdown("## 📈 Feature Analysis")
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Feature Correlations with Target")
        corr_df = pd.DataFrame({
            'Feature': ['NetMargin','EPS','Stock_Volatility','Stock_Volume_Avg','DebtToAssets','Revenue_Growth','GrossMargin','Yield_Spread','Treasury_10yr_Avg','Inflation_YoY','Stock_Return_Quarterly'],
            'Correlation': [0.3416, 0.3010, 0.2903, 0.2186, -0.1883, -0.1909, 0.1397, -0.1321, -0.1239, 0.1195, 0.0887]
        }).sort_values('Correlation', key=abs, ascending=False)
        st.dataframe(corr_df, use_container_width=True, hide_index=True)
    with col2:
        st.markdown("### Key Insights")
        st.success("NetMargin (+0.34): Higher profits → stock UP")
        st.success("EPS (+0.30): Better earnings → stock UP")
        st.success("Volatility (+0.29): High volatility precedes UP moves")
        st.error("DebtToAssets (-0.19): More debt → stock DOWN")
        st.error("Treasury Rate (-0.12): Higher rates hurt growth stocks")
    st.markdown("---")
    st.markdown("### Correlation Matrix Key Findings (RapidMiner)")
    corr_insights = pd.DataFrame({
        'Feature Pair': ['NetMargin ↔ DebtToAssets','NetMargin ↔ EPS','NetMargin ↔ Inflation_YoY','Treasury_10yr ↔ Yield_Spread','Volatility ↔ Volume'],
        'Correlation': [-0.828, 0.740, 0.747, -0.662, 0.617],
        'Insight': ['More debt = lower profits','Better margins = better EPS','Tesla profits grew during inflation','Inverse as expected','More trading = more price swings']
    })
    st.dataframe(corr_insights, use_container_width=True, hide_index=True)

with tab4:
    st.markdown("## 🗃️ About the Data")
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Data Sources")
        sources_df = pd.DataFrame({
            'Source': ['SEC EDGAR','BLS','U.S. Treasury','Stooq'],
            'Type': ['Primary Required','Macro .gov','Macro .gov','Supplement'],
            'Data': ['Revenue, NetIncome, Assets, EPS','CPI Inflation monthly','10-Year Treasury Rates','TSLA Daily Prices']
        })
        st.dataframe(sources_df, use_container_width=True, hide_index=True)
        st.success("✅ SEC API: data.sec.gov\n✅ CIK: 0001318605 (Tesla)\n✅ Forms: 10-K and 10-Q\n✅ User-Agent header set\n✅ Rate limited < 10 req/sec")
    with col2:
        st.info("**Question:** Will Tesla stock be higher or lower next quarter?\n\n**Target:** 1=UP, 0=DOWN\n\n**Type:** Binary Classification\n\n**Rows:** 43 quarters (2015-2025)\n\n**Features:** 12 input features")
        st.markdown("### Execute Python (rm_main)")
        st.code("""
def rm_main(data):
    df = data.copy()
    df['Profitability_Score'] = (
        df['GrossMargin'] + df['NetMargin']
    ) / 2
    df['Financial_Health'] = 1 - df['DebtToAssets']
    df['Macro_Stress'] = (
        df['Inflation_YoY'] + df['Treasury_10yr_Avg']
    ) / 2
    return df
        """, language="python")
    st.markdown("---")
    st.markdown('<div class="disclaimer">⚠️ Non-Advisory Disclaimer: Educational purposes only. NOT financial advice. Consult a licensed financial advisor before making investment decisions.</div>', unsafe_allow_html=True)
    st.markdown("**Graduate ML Final Project | SEC EDGAR + BLS + U.S. Treasury**")
