import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import pickle

from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Medical Insurance Cost Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Medical Insurance Cost Prediction")
st.caption("Regression Machine Learning Project | Pipeline")


# ---------------------------------------------------------
# Data Collection
# Keep insurance.csv in the same folder as this Python file.
# ---------------------------------------------------------
dataset_path = Path("C:\\Users\\admin\\Desktop\\Tops Technology\\Machine Learning\\data set\\0 Projects\\0 Final Projects\\Project 7 - Pipeline - Medical Cost\\insurance.csv")

if not dataset_path.exists():
    st.error(
        "Dataset file not found. Please keep 'insurance.csv' "
        "in the same folder as this Python file."
    )
    st.stop()


@st.cache_data
def load_data(file_path):
    return pd.read_csv(file_path)


df_original = load_data(str(dataset_path))


# ---------------------------------------------------------
# Required Columns
# ---------------------------------------------------------
required_columns = [
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region",
    "charges"
]

missing_columns = [
    column for column in required_columns
    if column not in df_original.columns
]

if missing_columns:
    st.error(f"Required columns are missing: {missing_columns}")
    st.stop()

df_original = df_original[required_columns].copy()


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
df = df_original.copy()

# Remove extra spaces from categorical values
categorical_columns = ["sex", "smoker", "region"]

for column in categorical_columns:
    df[column] = df[column].astype("string").str.strip()

# Convert numerical columns to numeric format
numeric_columns = ["age", "bmi", "children", "charges"]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Count and remove duplicate rows
duplicate_count = int(df.duplicated().sum())
df.drop_duplicates(inplace=True)

# Remove rows where target is missing
df.dropna(subset=["charges"], inplace=True)

if df.empty:
    st.error("No usable records remain after data cleaning.")
    st.stop()


# ---------------------------------------------------------
# Project Features and Target
# ---------------------------------------------------------
target_column = "charges"

feature_columns = [
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region"
]

num_col = ["age", "bmi", "children"]
cat_col = ["sex", "smoker", "region"]

X = df[feature_columns].copy()
y = df[target_column].copy()


# ---------------------------------------------------------
# Sidebar: Navigation ONLY
# ---------------------------------------------------------
st.sidebar.header("Navigation")

if "active_section" not in st.session_state:
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Collection", use_container_width=True):
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Cleaning", use_container_width=True):
    st.session_state.active_section = "Data Cleaning"

if st.sidebar.button("EDA - Exploratory Data Analysis", use_container_width=True):
    st.session_state.active_section = "EDA"

if st.sidebar.button("Train-Test Split", use_container_width=True):
    st.session_state.active_section = "Train-Test Split"

if st.sidebar.button("Pipeline Preprocessing", use_container_width=True):
    st.session_state.active_section = "Pipeline"

if st.sidebar.button("Model Training - 10 Models", use_container_width=True):
    st.session_state.active_section = "Model Training"

if st.sidebar.button("Best Model", use_container_width=True):
    st.session_state.active_section = "Best Model"

if st.sidebar.button("Prediction", use_container_width=True):
    st.session_state.active_section = "Prediction"

if st.sidebar.button("Save / Download Model", use_container_width=True):
    st.session_state.active_section = "Save Model"

active_section = st.session_state.active_section


# ---------------------------------------------------------
# Main Screen: Section-specific Settings
# ---------------------------------------------------------
test_size = st.session_state.get("test_size", 0.2)
random_state = st.session_state.get("random_state", 42)
cv_folds = st.session_state.get("cv_folds", 5)

analysis_type = None
selected_column = None
bivariate_column = None

if active_section == "Train-Test Split":
    st.header("Train-Test Split Settings")

    test_size = st.slider(
        "Select Test Size",
        min_value=0.1,
        max_value=0.5,
        value=float(test_size),
        step=0.1,
        key="test_size"
    )

    random_state = st.number_input(
        "Select Random State",
        min_value=0,
        max_value=1000,
        value=int(random_state),
        step=1,
        key="random_state"
    )

elif active_section == "EDA":
    st.header("EDA - Exploratory Data Analysis")

    analysis_type = st.selectbox(
        "Select Analysis Type",
        [
            "Target Distribution",
            "Univariate Analysis",
            "Bivariate Analysis",
            "Correlation Heatmap"
        ],
        key="insurance_eda_type"
    )

    if analysis_type == "Univariate Analysis":
        selected_column = st.selectbox(
            "Select Feature",
            feature_columns + [target_column],
            key="insurance_eda_feature"
        )

    elif analysis_type == "Bivariate Analysis":
        bivariate_column = st.selectbox(
            "Select Feature to Compare with Charges",
            feature_columns,
            key="insurance_eda_bivariate"
        )

elif active_section == "Model Training":
    st.header("Model Training Settings")

    cv_folds = st.slider(
        "Select Cross-Validation Folds",
        min_value=3,
        max_value=10,
        value=int(cv_folds),
        step=1,
        key="cv_folds"
    )


# ---------------------------------------------------------
# Train-Test Split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=float(test_size),
    random_state=int(random_state)
)


# ---------------------------------------------------------
# Pipeline Preprocessing
# Numerical: Imputer + StandardScaler
# Categorical: Imputer + OneHotEncoder
# ---------------------------------------------------------
def create_one_hot_encoder():
    # Compatible with older and newer scikit-learn versions.
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )


def create_preprocessor():
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", create_one_hot_encoder())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, num_col),
            ("categorical", categorical_pipeline, cat_col)
        ],
        remainder="drop"
    )

    return preprocessor


# ---------------------------------------------------------
# Create 10 Regression Models with Pipeline
# ---------------------------------------------------------
def create_models():
    models = {
        "Decision Tree Regressor": DecisionTreeRegressor(
            random_state=int(random_state)
        ),

        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150,
            random_state=int(random_state),
            n_jobs=-1
        ),

        "Gradient Boosting Regressor": GradientBoostingRegressor(
            random_state=int(random_state)
        ),

        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(),

        "Lasso Regression": Lasso(
            max_iter=20000
        ),

        "K-Nearest Neighbors Regressor": KNeighborsRegressor(
            n_neighbors=5
        ),

        "AdaBoost Regressor": AdaBoostRegressor(
            random_state=int(random_state)
        ),

        "Support Vector Regressor": SVR(),

        "Polynomial Regression": Pipeline(steps=[
            ("preprocessor", create_preprocessor()),
            ("polynomial", __import__("sklearn.preprocessing", fromlist=["PolynomialFeatures"]).PolynomialFeatures(
                degree=2,
                include_bias=False
            )),
            ("model", LinearRegression())
        ])
    }

    pipeline_models = {}

    for name, model in models.items():
        if name == "Polynomial Regression":
            pipeline_models[name] = model
        else:
            pipeline_models[name] = Pipeline(steps=[
                ("preprocessor", create_preprocessor()),
                ("model", model)
            ])

    return pipeline_models


# ---------------------------------------------------------
# Model Evaluation
# ---------------------------------------------------------
def evaluate_model(model, x_test_data, y_test_data):
    prediction = model.predict(x_test_data)

    mse = mean_squared_error(y_test_data, prediction)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_data, prediction)
    r2 = r2_score(y_test_data, prediction)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    }


# ---------------------------------------------------------
# Download Model
# The complete fitted Pipeline is saved.
# ---------------------------------------------------------
def download_model(model, model_name, file_name, button_label):
    model_package = {
        "model": model,
        "model_name": model_name,
        "feature_columns": feature_columns,
        "target_column": target_column,
        "numeric_columns": num_col,
        "categorical_columns": cat_col
    }

    model_bytes = pickle.dumps(model_package)

    st.download_button(
        label=button_label,
        data=model_bytes,
        file_name=file_name,
        mime="application/octet-stream"
    )


# ---------------------------------------------------------
# Clear Old Models if Settings Change
# ---------------------------------------------------------
current_training_config = (
    float(test_size),
    int(random_state),
    int(cv_folds)
)

if (
    "saved_training_config" in st.session_state
    and st.session_state.saved_training_config != current_training_config
):
    for key in [
        "trained_models",
        "model_results",
        "best_model",
        "best_model_name",
        "saved_training_config"
    ]:
        st.session_state.pop(key, None)


# ---------------------------------------------------------
# Data Collection
# ---------------------------------------------------------
if active_section == "Data Collection":
    st.header("Data Collection")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{df_original.shape[0]:,}")
    col2.metric("Total Columns", df_original.shape[1])
    col3.metric("Target Column", target_column)

    st.subheader("Dataset Path")
    st.write(str(dataset_path))

    st.subheader("Dataset Preview")
    st.dataframe(df_original.head(), use_container_width=True)

    st.subheader("Dataset Columns")
    st.write(df_original.columns.tolist())

    st.subheader("Dataset Information")
    info_df = pd.DataFrame({
        "Column": df_original.columns,
        "Data Type": df_original.dtypes.astype(str).values,
        "Missing Values": df_original.isnull().sum().values
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Target Feature - Charges")
    chart = px.histogram(
        df,
        x=target_column,
        nbins=40,
        title="Medical Insurance Charges Distribution"
    )
    st.plotly_chart(chart, use_container_width=True)


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
elif active_section == "Data Cleaning":
    st.header("Data Cleaning")

    col1, col2, col3 = st.columns(3)
    col1.metric("Original Rows", f"{df_original.shape[0]:,}")
    col2.metric("Cleaned Rows", f"{df.shape[0]:,}")
    col3.metric("Duplicates Removed", f"{duplicate_count}")

    st.subheader("Missing Values Before Cleaning")
    missing_before = df_original.isnull().sum().reset_index()
    missing_before.columns = ["Column", "Missing Values"]
    st.dataframe(missing_before, use_container_width=True)

    st.subheader("Missing Values After Cleaning")
    missing_after = df.isnull().sum().reset_index()
    missing_after.columns = ["Column", "Missing Values"]
    st.dataframe(missing_after, use_container_width=True)

    st.subheader("Cleaning Steps")
    st.write("1. Removed extra spaces from categorical values.")
    st.write("2. Converted numerical columns into numeric format.")
    st.write("3. Removed duplicate rows.")
    st.write("4. Removed rows where target Charges was missing.")
    st.write(
        "5. Missing feature values, if present, are handled inside the "
        "Pipeline using SimpleImputer."
    )

    st.subheader("Cleaned Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)


# ---------------------------------------------------------
# EDA
# ---------------------------------------------------------
elif active_section == "EDA":
    if analysis_type == "Target Distribution":
        col1, col2 = st.columns(2)

        with col1:
            chart = px.histogram(
                df,
                x=target_column,
                nbins=40,
                title="Insurance Charges Distribution"
            )
            st.plotly_chart(chart, use_container_width=True)

        with col2:
            chart = px.box(
                df,
                y=target_column,
                title="Insurance Charges Boxplot"
            )
            st.plotly_chart(chart, use_container_width=True)

    elif analysis_type == "Univariate Analysis":
        col1, col2 = st.columns(2)

        if selected_column in num_col + [target_column]:
            chart1 = px.histogram(
                df,
                x=selected_column,
                title=f"Distribution of {selected_column}"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.box(
                df,
                y=selected_column,
                title=f"Boxplot of {selected_column}"
            )
            col2.plotly_chart(chart2, use_container_width=True)

        else:
            count_df = (
                df[selected_column]
                .value_counts()
                .rename_axis(selected_column)
                .reset_index(name="Count")
            )

            chart1 = px.bar(
                count_df,
                x=selected_column,
                y="Count",
                title=f"Count of {selected_column}"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.pie(
                df,
                names=selected_column,
                title=f"Distribution of {selected_column}"
            )
            col2.plotly_chart(chart2, use_container_width=True)

    elif analysis_type == "Bivariate Analysis":
        col1, col2 = st.columns(2)

        if bivariate_column in num_col:
            chart1 = px.scatter(
                df,
                x=bivariate_column,
                y=target_column,
                color="smoker",
                title=f"{bivariate_column} vs Insurance Charges"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.box(
                df,
                x="smoker",
                y=target_column,
                color="smoker",
                title="Insurance Charges by Smoking Status"
            )
            col2.plotly_chart(chart2, use_container_width=True)

        else:
            average_charges = (
                df.groupby(bivariate_column)[target_column]
                .mean()
                .reset_index()
            )

            chart1 = px.bar(
                average_charges,
                x=bivariate_column,
                y=target_column,
                title=f"Average Charges by {bivariate_column}"
            )
            col1.plotly_chart(chart1, use_container_width=True)

            chart2 = px.box(
                df,
                x=bivariate_column,
                y=target_column,
                title=f"Charges Distribution by {bivariate_column}"
            )
            col2.plotly_chart(chart2, use_container_width=True)

    elif analysis_type == "Correlation Heatmap":
        corr = df[num_col + [target_column]].corr()

        chart = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            title="Numerical Feature Correlation Heatmap"
        )
        st.plotly_chart(chart, use_container_width=True)


# ---------------------------------------------------------
# Train-Test Split Summary
# ---------------------------------------------------------
elif active_section == "Train-Test Split":
    st.header("Train-Test Split Summary")

    st.write(f"X Train Shape: {X_train.shape}")
    st.write(f"X Test Shape: {X_test.shape}")
    st.write(f"Y Train Shape: {y_train.shape}")
    st.write(f"Y Test Shape: {y_test.shape}")

    st.write("Training Target Summary:")
    st.write(y_train.describe())

    st.write("Testing Target Summary:")
    st.write(y_test.describe())

    st.success(
        "Train-test split completed. The test data is kept separate "
        "for final model evaluation."
    )


# ---------------------------------------------------------
# Pipeline Preprocessing
# ---------------------------------------------------------
elif active_section == "Pipeline":
    st.header("Pipeline Preprocessing")

    st.write(
        "A Pipeline combines preprocessing and model training into one "
        "reusable workflow. The same fitted preprocessing is automatically "
        "applied to new prediction data."
    )

    st.subheader("Numerical Pipeline")
    st.code(
        'SimpleImputer(strategy="median")\n'
        '        |\n'
        'StandardScaler()'
    )
    st.write("Numerical Columns:", num_col)

    st.subheader("Categorical Pipeline")
    st.code(
        'SimpleImputer(strategy="most_frequent")\n'
        '        |\n'
        'OneHotEncoder(handle_unknown="ignore")'
    )
    st.write("Categorical Columns:", cat_col)

    st.subheader("ColumnTransformer")
    st.code(
        'ColumnTransformer(\n'
        '    transformers=[\n'
        '        ("numeric", numeric_pipeline, num_col),\n'
        '        ("categorical", categorical_pipeline, cat_col)\n'
        '    ]\n'
        ')'
    )

    st.subheader("Complete Machine Learning Pipeline")
    st.code(
        'Pipeline(steps=[\n'
        '    ("preprocessor", create_preprocessor()),\n'
        '    ("model", selected_regression_model)\n'
        '])'
    )

    st.success(
        "Each regression model is trained with its own complete Pipeline. "
        "Preprocessing is fitted on training data only, helping prevent leakage."
    )


# ---------------------------------------------------------
# Model Training: 10 Regression Models
# ---------------------------------------------------------
elif active_section == "Model Training":
    st.header("Train 10 Regression Models")
    st.write(
        "Each model uses a preprocessing Pipeline. "
        "Cross-validation is performed on training data only."
    )

    if st.button("Train All 10 Models"):
        all_models = create_models()
        trained_models = {}
        result_list = []

        progress = st.progress(0)
        status = st.empty()

        total_models = len(all_models)

        for index, (name, model) in enumerate(all_models.items()):
            status.write(f"Cross-validating and training: {name}")

            # Cross-validation on training data only
            cv_scores = cross_val_score(
                model,
                X_train,
                y_train,
                cv=int(cv_folds),
                scoring="neg_root_mean_squared_error",
                n_jobs=None
            )

            cv_rmse = -cv_scores.mean()

            # Fit final model on complete training data
            model.fit(X_train, y_train)

            trained_models[name] = model

            # Evaluate on untouched test data
            scores = evaluate_model(
                model,
                X_test,
                y_test
            )

            scores["Model"] = name
            scores["CV RMSE"] = cv_rmse
            scores["CV RMSE Std"] = cv_scores.std()

            result_list.append(scores)

            progress.progress((index + 1) / total_models)

        results_df = pd.DataFrame(result_list)

        # Select best using CV RMSE, not test RMSE
        results_df.sort_values(
            "CV RMSE",
            ascending=True,
            inplace=True
        )
        results_df.reset_index(drop=True, inplace=True)

        st.session_state.trained_models = trained_models
        st.session_state.model_results = results_df
        st.session_state.saved_training_config = current_training_config

        st.success("All 10 regression models trained successfully!")
        status.empty()

    if "model_results" in st.session_state:
        results_df = st.session_state.model_results

        st.subheader("Model Performance Comparison")
        st.dataframe(results_df, use_container_width=True)

        st.subheader("CV RMSE Comparison - Lower is Better")
        chart = px.bar(
            results_df,
            x="Model",
            y="CV RMSE",
            title="Cross-Validation RMSE Comparison",
            text_auto=".2f"
        )
        st.plotly_chart(chart, use_container_width=True)

        st.subheader("Test R² Score Comparison")
        chart = px.bar(
            results_df,
            x="Model",
            y="R2 Score",
            title="Test R² Score Comparison",
            text_auto=".3f"
        )
        st.plotly_chart(chart, use_container_width=True)

        st.subheader("Download Specific Model")
        download_choice = st.selectbox(
            "Select a model to download",
            list(st.session_state.trained_models.keys()),
            key="insurance_download_model"
        )

        download_model(
            st.session_state.trained_models[download_choice],
            download_choice,
            download_choice.lower().replace(" ", "_") + ".pkl",
            "Download Selected Model"
        )

        comparison_csv = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Model Comparison CSV",
            data=comparison_csv,
            file_name="insurance_model_comparison.csv",
            mime="text/csv"
        )

    else:
        st.info("Click 'Train All 10 Models' to train and compare the models.")


# ---------------------------------------------------------
# Best Model
# ---------------------------------------------------------
elif active_section == "Best Model":
    st.header("Best Model Selection")

    if "model_results" in st.session_state:
        results_df = st.session_state.model_results.copy()

        # Best model = lowest cross-validation RMSE
        best_row = results_df.iloc[0]
        best_model_name = best_row["Model"]
        best_model = st.session_state.trained_models[best_model_name]

        st.subheader("All Model Results")
        st.dataframe(results_df, use_container_width=True)

        st.success(f"Best Model: {best_model_name}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("CV RMSE", f"{best_row['CV RMSE']:,.2f}")
        col2.metric("Test MAE", f"{best_row['MAE']:,.2f}")
        col3.metric("Test RMSE", f"{best_row['RMSE']:,.2f}")
        col4.metric("Test R² Score", f"{best_row['R2 Score']:.4f}")

        st.session_state.best_model = best_model
        st.session_state.best_model_name = best_model_name

        st.subheader("Actual vs Predicted Charges")
        predictions = best_model.predict(X_test)

        comparison_df = pd.DataFrame({
            "Actual Charges": y_test.values,
            "Predicted Charges": predictions
        })

        chart = px.scatter(
            comparison_df,
            x="Actual Charges",
            y="Predicted Charges",
            title="Actual vs Predicted Insurance Charges"
        )
        st.plotly_chart(chart, use_container_width=True)

        st.subheader("Save Best Pipeline")
        download_model(
            best_model,
            best_model_name,
            "insurance_best_pipeline.pkl",
            "Download Best Model Pipeline"
        )

        st.caption(
            "Best model is selected by the lowest cross-validation RMSE "
            "on the training data. Test metrics are reported separately."
        )

    else:
        st.info("First go to Model Training and train all 10 models.")


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
elif active_section == "Prediction":
    st.header("Medical Insurance Cost Prediction")

    if "best_model" not in st.session_state:
        st.warning("Please train all 10 models and select the Best Model first.")

    else:
        best_model = st.session_state.best_model
        best_model_name = st.session_state.best_model_name

        st.info(f"Prediction Model: {best_model_name}")

        with st.form("insurance_prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                age = st.number_input(
                    "Age",
                    min_value=int(df["age"].min()),
                    max_value=int(df["age"].max()),
                    value=int(df["age"].median()),
                    step=1
                )

                sex = st.selectbox(
                    "Sex",
                    sorted(df["sex"].dropna().unique().tolist())
                )

            with col2:
                bmi = st.number_input(
                    "BMI",
                    min_value=float(df["bmi"].min()),
                    max_value=float(df["bmi"].max()),
                    value=float(df["bmi"].median()),
                    step=0.1
                )

                children = st.number_input(
                    "Number of Children",
                    min_value=int(df["children"].min()),
                    max_value=int(df["children"].max()),
                    value=int(df["children"].median()),
                    step=1
                )

            with col3:
                smoker = st.selectbox(
                    "Smoker",
                    sorted(df["smoker"].dropna().unique().tolist())
                )

                region = st.selectbox(
                    "Region",
                    sorted(df["region"].dropna().unique().tolist())
                )

            predict_button = st.form_submit_button(
                "Predict Insurance Charges",
                use_container_width=True
            )

        if predict_button:
            input_data = pd.DataFrame([{
                "age": age,
                "sex": sex,
                "bmi": bmi,
                "children": children,
                "smoker": smoker,
                "region": region
            }], columns=feature_columns)

            # Pipeline applies imputation, scaling, encoding and model.
            prediction = best_model.predict(input_data)[0]

            st.subheader("Prediction Result")
            st.success("Insurance cost prediction completed!")

            st.metric(
                "Estimated Medical Insurance Charges",
                f"$ {prediction:,.2f}"
            )

            st.caption(
                "This is an estimate based on patterns in the training dataset. "
                "It is not an actual insurance quote."
            )


# ---------------------------------------------------------
# Save / Download Model
# ---------------------------------------------------------
elif active_section == "Save Model":
    st.header("Save / Download Best Model")

    if "best_model" in st.session_state:
        st.success(
            f"Best Model Available: {st.session_state.best_model_name}"
        )

        st.write(
            "The downloaded .pkl file contains the complete fitted Pipeline, "
            "including SimpleImputer, StandardScaler, OneHotEncoder and "
            "the trained regression model."
        )

        download_model(
            st.session_state.best_model,
            st.session_state.best_model_name,
            "insurance_best_pipeline.pkl",
            "Download Complete Best Pipeline"
        )

        st.info(
            "For future predictions, load this complete Pipeline and pass "
            "a DataFrame with the original input feature names."
        )

    else:
        st.warning(
            "Best model is not available yet. First train all 10 models "
            "and open the Best Model section."
        )
