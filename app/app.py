import streamlit as st
import pickle
import pandas as pd
import plotly.express as px
import os


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Bengaluru House Price Prediction",
    page_icon="🏠",
    layout="wide"
)


# =====================================================
# PATHS
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "house_price_model.pkl"
)


PREPROCESSOR_PATH = os.path.join(
    BASE_DIR,
    "models",
    "preprocessor.pkl"
)


DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "bengaluru_house_prices.csv"
)



# =====================================================
# LOAD MODEL FILES
# =====================================================

model = pickle.load(
    open(
        MODEL_PATH,
        "rb"
    )
)


preprocessor = pickle.load(
    open(
        PREPROCESSOR_PATH,
        "rb"
    )
)


df = pd.read_csv(DATA_PATH)



# =====================================================
# CLEAN DATA FOR VISUALIZATION
# =====================================================

chart_df = df.copy()


chart_df["total_sqft"] = pd.to_numeric(
    chart_df["total_sqft"],
    errors="coerce"
)


chart_df = chart_df.dropna(
    subset=[
        "total_sqft",
        "price",
        "bath",
        "location"
    ]
)



# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title(
    "🏠 House Price Predictor"
)


st.sidebar.success(
    "Linear Regression Model"
)


st.sidebar.write(
"""
Features:

📍 Location

📐 Total Sqft

🛁 Bathrooms

🛏️ BHK
"""
)



# =====================================================
# TITLE
# =====================================================

st.title(
    "🏠 Bengaluru House Price Prediction"
)


st.write(
    "Predict Bengaluru house prices using Machine Learning"
)


st.divider()



# =====================================================
# INPUT SECTION
# =====================================================

col1, col2 = st.columns(2)



with col1:

    location = st.selectbox(
        "📍 Select Location",
        sorted(
            df["location"]
            .dropna()
            .unique()
        )
    )


    total_sqft = st.number_input(
        "📐 Total Square Feet",
        min_value=300,
        value=1200
    )



with col2:


    bath = st.number_input(
        "🛁 Bathrooms",
        min_value=1,
        value=2
    )


    bhk = st.number_input(
        "🛏️ Bedrooms (BHK)",
        min_value=1,
        value=2
    )



st.divider()



# =====================================================
# PREDICTION
# =====================================================


if st.button(
    "🏡 Predict Price"
):


    input_data = pd.DataFrame(
    {
        "area_type": ["Super built-up  Area"],
        "availability": ["Ready To Move"],
        "location": [str(location)],
        "size": [str(f"{bhk} BHK")],
        "society": ["Unknown"],
        "total_sqft": [str(total_sqft)],
        "bath": [str(bath)],
        "balcony": [str(2)]
    }
    )


    input_data = input_data.astype(str)

    transformed_data = preprocessor.transform(
        input_data
    )


    prediction = model.predict(
        transformed_data
    )[0]



    st.success(
        "Prediction Completed ✅"
    )


    st.metric(
        "🏡 Estimated Price",
        f"₹ {prediction:.2f} Lakhs"
    )



# =====================================================
# DATA VISUALIZATION
# =====================================================


st.divider()


st.header(
    "📊 Data Insights"
)



c1,c2 = st.columns(2)



with c1:


    fig1 = px.histogram(
        chart_df,
        x="price",
        nbins=40,
        title="House Price Distribution"
    )


    st.plotly_chart(
        fig1,
        use_container_width=True
    )



with c2:


    fig2 = px.scatter(
        chart_df,
        x="total_sqft",
        y="price",
        color="bath",
        hover_name="location",
        title="Area vs Price"
    )


    st.plotly_chart(
        fig2,
        use_container_width=True
    )



# =====================================================
# TOP LOCATIONS
# =====================================================


st.header(
    "🏘️ Top Locations"
)


top_locations = (
    chart_df["location"]
    .value_counts()
    .head(10)
)



fig3 = px.bar(
    x=top_locations.index,
    y=top_locations.values,
    title="Top 10 Locations"
)


st.plotly_chart(
    fig3,
    use_container_width=True
)



# =====================================================
# DATA PREVIEW
# =====================================================


st.header(
    "📋 Dataset Preview"
)


st.dataframe(
    chart_df.head(10),
    use_container_width=True
)



# =====================================================
# ABOUT PROJECT
# =====================================================


st.divider()


st.header(
    "📘 About Project"
)


st.markdown(
"""
### Bengaluru House Price Prediction

Machine Learning application to predict Bengaluru house prices.

### Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-Learn
- Plotly

### Model

Linear Regression

### Developed By

**Satwika Lankela**
"""
)