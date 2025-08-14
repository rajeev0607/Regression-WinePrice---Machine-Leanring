import streamlit as st
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import pickle
import time


# Page options
pages = [
    "Home",
    "Introduction",
    "Problem Statement",
    "Data Preprocessing",
    "EDA",
    "Model Building",
    "Prediction",
    "Observation and Conclusion",
    "Assumptions",
    "Limitations"
]

st.set_page_config(page_title="Restaurant Revenue Prediction", layout="wide")
st.sidebar.title("Navigation")
selected_page = st.sidebar.radio("Go to", pages)

# Shared state
if "df" not in st.session_state:
    st.session_state.df = None

# Page: Home
if selected_page == "Home":
    st.title("Restaurant Revenue Prediction")
    st.markdown("""
    Welcome to the **Restaurant Revenue Prediction** project!

    This interactive web app guides you through a complete machine learning pipeline for predicting restaurant revenue based on various input features like location, type, marketing efforts, and more.

    #### 🔍 Key Components:
    - **Introduction**
    - **Problem Statement**
    - **Data Processing**
    - **EDA**
    - **Model Building**
    - **Prediction**
    - **Observations, Assumptions, and Limitations**

    Use the sidebar to navigate through each step.
    """)

# Page: Introduction
elif selected_page == "Introduction":
    st.title("🧾 Introduction")
    st.markdown("""
    The restaurant industry is highly competitive and influenced by multiple factors like location, pricing, promotions, and customer behavior.

    This project aims to build a **machine learning-based revenue prediction model** for restaurants using these factors. The app walks users through a complete ML pipeline — from data upload to model training and revenue prediction.

    Whether you're a data science enthusiast or a business analyst, this tool offers insights into what drives restaurant revenue and how data can guide smarter business decisions.
    """)

# Page: Problem Statement
elif selected_page == "Problem Statement":
    st.title("❓ Problem Statement")
    st.markdown("""
    ### 🎯 Objective
    To build a predictive model that estimates **monthly revenue** for restaurants based on various operational and customer-related features.

    ### ⚠️ Key Challenges
    - Understanding the impact of multiple features (e.g., customers, price, promotions).
    - Handling non-linear relationships between input features and revenue.
    - Ensuring model generalization on unseen data.

    ### 💼 Use Cases
    - Forecast revenue for budgeting and planning.
    - Evaluate business strategies (e.g., pricing, marketing).
    - Support location or cuisine-based business decisions.
    - Help investors assess potential profitability.
    """)


elif selected_page == "Data Preprocessing":
    st.title("🧹 Data Preprocessing ")


    st.markdown("""
    ### Data Preprocessing

    Data preprocessing is a crucial step to ensure the data is clean, consistent, and ready for modeling. Here's how the raw restaurant data was prepared:

    ---

    
    ### ✅ Preprocessing Steps:
    - Handled missing values.
    - Encoded categorical variables.
    - Feature Scaling
    - Feature Selection (Optional)
    - Split data into training and testing sets.
    

    #### 1️⃣ Handling Missing Values
    - Checked for missing/null values across all features.
    - Since the dataset is simulated, missing values were minimal.
    - Applied appropriate imputation techniques (e.g., mean or median), or dropped records if necessary.

    ---

    #### 2️⃣ Encoding Categorical Variables
    - Identified categorical columns like `Cuisine Type`.
    - Applied:
    - **Label Encoding** for ordinal data.
    - **One-Hot Encoding** for nominal data to avoid false ordinal relationships.

    ---

    #### 3️⃣ Feature Scaling
    - Features like `Menu_Price`, `Marketing_Spend`, and `Avg_Customer_Spending` were on different scales.
    - Applied:
    - **StandardScaler** or **MinMaxScaler** for normalization.
    - Essential for distance-based models like **KNN** to perform effectively.

    ---

    #### 4️⃣ Feature Selection (Optional)
    - Analyzed feature importance and correlation matrix.
    - Removed any constant, duplicate, or irrelevant features.

    ---

    #### 5️⃣ Data Splitting
    - Divided the dataset into:
    - **Training Set** for model learning.
    - **Test Set** for evaluating generalization performance.

    ---

    #### ✅ Final Processed Data
    - Cleaned and consistent
    - No missing values
    - Encoded categorical features
    - Scaled numerical features
    - Ready for model building
    """)



    

# Page: EDA
elif selected_page == "EDA":
    st.title("📊 Exploratory Data Analysis (EDA)")

    st.markdown("""
    ### Exploratory Data Analysis (EDA)

    EDA helps uncover patterns, trends, and relationships in the data before modeling. Here's a summary of key insights from the dataset:

    ---

    ### 🔍 Key Observations:

    #### 1️⃣ Revenue Distribution
    - Revenue is **right-skewed**, indicating a few high-earning restaurants.
    - Consider applying **log transformation** to normalize the target variable.

    ---

    #### 2️⃣ Correlation Analysis
    - Strong positive correlation between:
    - `Number_of_Customers`
    - `Average_Customer_Spending`
    - `Menu_Price` and `Revenue`
    - Visualized using a **heatmap** to understand feature relationships.

    ---

    #### 3️⃣ Impact of Marketing & Promotions
    - **Moderate effect** observed.
    - Restaurants running promotions tend to show slightly **higher revenues**.

    ---

    #### 4️⃣ Cuisine Type Influence
    - Some cuisine types generate **more revenue on average**.
    - Compared using **box plots** across cuisine categories.

    ---

    #### 5️⃣ Customer Reviews
    - Mixed correlation:
    - Extremely **low reviews** tend to correlate with **lower revenue**.
    - But higher reviews don’t guarantee higher income.

    ---

    ### 📈 Visuals Used:
    - Histogram of **Revenue**
    - **Correlation Heatmap**
    - **Box plots**: Cuisine Type vs Revenue
    - **Scatter plots**: Marketing Spend vs Revenue

    ---
    """)

# Page: Model Building
elif selected_page == "Model Building":
    st.title("🧠 Model Building")

    st.markdown("""
    ### Model Building

    This project uses **K-Nearest Neighbors (KNN) Regression** to predict monthly restaurant revenue based on various input features.

    ---

    ### 🔧 Why KNN?
    - Simple and intuitive algorithm.
    - Effective for **small to medium-sized datasets**.
    - Makes predictions based on the **average revenue of the nearest neighbors**.
    - Works well for **non-linear relationships** between features and revenue.

    ---

    ### ⚙️ Steps in Model Building:
    1️⃣ **Train-Test Split**  
    - Divided data into training and testing sets to evaluate generalization.

    2️⃣ **Initialize the KNN Regressor**  
    - Selected an optimal number of neighbors (k) using cross-validation.

    3️⃣ **Train the Model**  
    - Fitted the model using training data.

    4️⃣ **Make Predictions**  
    - Predicted revenue on test set using the trained model.

    5️⃣ **Evaluate the Model**  
    - Used regression metrics to assess prediction accuracy.

    ---

    ### 📊 Model Evaluation Metrics:

    | Metric     | Description                                                  |
    |------------|--------------------------------------------------------------|
    | **R² Score** | Proportion of variance in revenue explained by the model     |
    | **MAE**      | Mean Absolute Error – average of absolute prediction errors |
    | **RMSE**     | Root Mean Squared Error – penalizes larger errors           |

    ---
    """)


# Page: Prediction
elif selected_page == "Prediction":
    st.title("🔮 Prediction")

    st.markdown("""
    ### What is Prediction?

    Prediction in machine learning refers to the process of using a **trained model** to estimate or forecast the **target variable** based on new input data.

    ---

    ### 🧠 In This Project:
    We predict **monthly restaurant revenue** based on the following user-provided features:
    - **Number of Customers**
    - **Menu Pricing**
    - **Marketing Spend**
    - **Cuisine Type**
    - **Customer Reviews**
    - **Promotions**
    - **Average Spending per Customer**

    ---

    ### 📌 Goal of Prediction:
    To support:
    - **Revenue Forecasting**
    - **Business Strategy Evaluation**
    - **Data-Driven Decision Making** for stakeholders like restaurant owners, analysts, and investors.

    ---

    ### ⚙️ Prediction Logic:
    1. **Input Collection:**
    - User inputs via `st.selectbox`, `st.slider`, or similar Streamlit widgets.
    2. **Data Preparation:**
    - Inputs are formatted to match the structure and scaling of the training dataset.
    3. **Prediction:**
    - The trained model is used to make the revenue estimate:
        ```python
        prediction = model.predict(user_input_df)
        ```
    4. **Display Result:**
    - Prediction is displayed clearly and professionally:
        ```python
        st.success(f"📈 Predicted Monthly Revenue: ₹ {prediction[0]:,.2f}")
        ```

    ---

    ### ✅ Output:
    #### A clean, estimated monthly revenue value that helps users **simulate scenarios** and **plan effectively** based on their input business parameters.
    """)




    st.markdown("""
    Enter restaurant features below to predict monthly revenue.
    """)
    Number_of_Customers = st.selectbox("Number of Customers", list(range(10, 99)))
    Menu_Price = st.selectbox("Menu Price", [round(x, 2) for x in np.arange(10.0, 49.97, 0.5)])
    Marketing_Spend = st.selectbox("Marketing Spend", [round(x, 2) for x in np.arange(0.0, 49.90, 0.5)])
    Cuisine_Type = st.selectbox("Cuisine Type", [0, 1, 2, 3])
    Average_Customer_Spending = st.selectbox("Avg Customer Spending", [round(x, 2) for x in np.arange(10.0, 49.90, 0.5)])
    Promotions = st.selectbox("Promotions", [0, 1])
    Reviews = st.selectbox("Reviews", list(range(0, 100)))

    if st.button("💰💲 Predict Revenue 💲💰"):
        with open("resturentRevune.pkl", "rb") as f:
            model = pickle.load(f)

        input_data = pd.DataFrame([[
            Number_of_Customers,
            Menu_Price,
            Marketing_Spend,
            Cuisine_Type,
            Average_Customer_Spending,
            Promotions,
            Reviews
        ]], columns=[
            "Number_of_Customers",
            "Menu_Price",
            "Marketing_Spend",
            "Cuisine_Type",
            "Average_Customer_Spending",
            "Promotions",
            "Reviews"
        ])

        prediction = model.predict(input_data)
        st.success(f"📈 Predicted Monthly Revenue: ₹ {prediction[0]:,.2f}")

# Page: Observation and Conclusion
elif selected_page == "Observation and Conclusion":
    st.title("📌 Observation and Conclusion")
    st.markdown("""
    ### Key Observations:
    - Customer count and average spending are strong predictors.
    - Marketing spend and promotions can boost revenue.

    ### Conclusion:
    - KNN regression provides meaningful predictions.
    - With proper tuning and scaling, it performs well for revenue forecasting.
    """)

# Page: Assumptions
elif selected_page == "Assumptions":
    st.title("📋 Assumptions")
    st.markdown("""
    - Data is preprocessed and cleaned.
    - No major outliers or missing values.
    - The selected features are relevant to revenue.
    - User input matches training data format.
    """)
    

# Page: Limitations
elif selected_page == "Limitations":
    st.title("⚠️ Limitations")
    st.markdown("""
    - Simulated data may not fully reflect real-world dynamics.
    - KNN performance may degrade with large datasets.
    - Model assumes static feature relationships.
    - External factors (e.g., market trends) are not captured.
    """)
