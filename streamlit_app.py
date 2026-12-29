
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =====================================================
# CONFIGURATION
# =====================================================

# streamlit_app.py is in the repository root
ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "instagram_final_model.joblib"

st.set_page_config(
    page_title="Fake Social Intelligence v3",
    page_icon="🔍",
    layout="wide"
)

FEATURES = [
    "follower_following_ratio",
    "user_biography_length",
    "user_follower_count",
    "user_following_count",
    "user_has_profil_pic",
    "user_is_private",
    "user_media_count",
    "username_digit_count",
    "username_length"
]


# =====================================================
# STYLING
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: var(--background-color);
    color: var(--text-color);
}

.block-container {
    padding-top: 1.5rem;
}

.hero {
    background: linear-gradient(120deg, #101827, #263e68);
    padding: 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    font-size: 32px;
}

.hero p {
    color: #d1d5db;
}

div[data-testid="stMetric"] {
    background-color: var(--secondary-background-color);
    color: var(--text-color);
    padding: 18px;
    border-radius: 12px;
    border: 1px solid var(--border-color);
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: var(--secondary-background-color);
    color: var(--text-color);
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    required_keys = ["model", "threshold", "features"]

    for key in required_keys:
        if key not in bundle:
            raise ValueError(
                f"Model bundle is missing required key: {key}"
            )

    return bundle


try:
    bundle = load_model()

    model = bundle["model"]
    threshold = float(bundle["threshold"])
    features = bundle["features"]

except Exception as error:
    st.error(f"Model loading failed: {error}")

    st.info(
        "Expected model location: "
        "models/instagram_final_model.joblib"
    )

    st.stop()


# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_accounts(data):

    X = data[features].copy()

    for column in features:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if X.isnull().any().any():
        raise ValueError(
            "Input contains missing or invalid feature values."
        )

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = data.copy()

    results["estimated_fake_score"] = probabilities
    results["predicted_class"] = predictions

    results["prediction_label"] = np.where(
        predictions == 1,
        "Potential fake",
        "Potential genuine"
    )

    results["threshold_used"] = threshold

    return results


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>🔍 Fake Social Intelligence v3</h1>
    <p>Intelligent Social Media Account Screening System</p>
    <p>Research Prototype | Instagram Platform</p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("System Information")

st.sidebar.write("**Platform:** Instagram")
st.sidebar.write("**Algorithm:** XGBoost")
st.sidebar.write("**Calibration:** Sigmoid")
st.sidebar.write("**Input Features:** 9")

st.sidebar.divider()

st.sidebar.subheader("Decision Configuration")

st.sidebar.metric(
    "Model Threshold",
    f"{threshold:.4f}"
)

st.sidebar.divider()

st.sidebar.subheader("Research Disclaimer")

st.sidebar.caption(
    "This system provides experimental screening estimates. "
    "It cannot independently verify account identity or prove "
    "that an account is fake."
)


# =====================================================
# DASHBOARD
# =====================================================

st.subheader("Account Analysis Dashboard")

st.write(
    "Analyze individual Instagram accounts or upload "
    "a dataset containing multiple accounts."
)

manual_tab, bulk_tab = st.tabs([
    "👤 Single Account Analysis",
    "📂 Bulk CSV Analysis"
])


# =====================================================
# TAB 1: MANUAL INPUT
# =====================================================

with manual_tab:

    st.subheader("Enter Account Information")

    st.write(
        "Fill in all nine account features to generate "
        "an individual account screening result."
    )

    with st.form("account_form"):

        st.markdown("### 1. Account Statistics")

        col1, col2, col3 = st.columns(3)

        with col1:
            followers = st.number_input(
                "Follower Count",
                min_value=0,
                value=500,
                step=1
            )

        with col2:
            following = st.number_input(
                "Following Count",
                min_value=0,
                value=300,
                step=1
            )

        with col3:
            media = st.number_input(
                "Media Count",
                min_value=0,
                value=20,
                step=1
            )

        st.divider()

        st.markdown("### 2. Profile Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            bio_length = st.number_input(
                "Biography Length",
                min_value=0,
                value=50,
                step=1
            )

        with col2:
            profile_picture = st.selectbox(
                "Profile Picture Available?",
                options=[1, 0],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col3:
            is_private = st.selectbox(
                "Private Account?",
                options=[1, 0],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        st.divider()

        st.markdown("### 3. Username Information")

        col1, col2 = st.columns(2)

        with col1:
            username_length = st.number_input(
                "Username Length",
                min_value=0,
                value=12,
                step=1
            )

        with col2:
            username_digits = st.number_input(
                "Number of Digits in Username",
                min_value=0,
                value=2,
                step=1
            )

        st.divider()

        st.markdown("### 4. Calculated Feature")

        if following == 0:
            ratio = 0.0

            st.info(
                "Following count is zero. "
                "Follower/following ratio is set to 0."
            )
        else:
            ratio = followers / following

        st.metric(
            "Follower / Following Ratio",
            f"{ratio:.4f}"
        )

        submitted = st.form_submit_button(
            "Analyze Instagram Account",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if username_digits > username_length:

            st.error(
                "Username digit count cannot exceed username length."
            )

        else:

            account = pd.DataFrame([{
                "follower_following_ratio": ratio,
                "user_biography_length": bio_length,
                "user_follower_count": followers,
                "user_following_count": following,
                "user_has_profil_pic": profile_picture,
                "user_is_private": is_private,
                "user_media_count": media,
                "username_digit_count": username_digits,
                "username_length": username_length
            }])

            try:
                result = predict_accounts(account).iloc[0]

                score = float(
                    result["estimated_fake_score"]
                )

                prediction = result["prediction_label"]

                st.divider()

                st.subheader("Account Screening Result")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Estimated Fake Score",
                    f"{score * 100:.2f}%"
                )

                col2.metric(
                    "Model Classification",
                    prediction
                )

                st.progress(
                    min(max(score, 0.0), 1.0),
                    text="Estimated positive-class score"
                )

                if prediction == "Potential fake":

                    st.warning(
                        "The model classified this account "
                        "as Potential fake."
                    )

                else:

                    st.success(
                        "The model classified this account "
                        "as Potential genuine."
                    )

                st.caption(
                    "This is a model-generated estimate, "
                    "not a verified account authenticity score."
                )

                result_csv = pd.DataFrame(
                    [result]
                ).to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Account Result",
                    data=result_csv,
                    file_name="single_account_result.csv",
                    mime="text/csv"
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


# =====================================================
# TAB 2: BULK CSV
# =====================================================

with bulk_tab:

    st.subheader("Bulk Account Screening")

    st.write(
        "Upload a CSV file containing the nine required "
        "Instagram features."
    )

    uploaded_file = st.file_uploader(
        "Choose Instagram CSV",
        type=["csv"],
        key="bulk_csv"
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            st.write(
                f"**Uploaded records:** {len(df):,}"
            )

            missing = [
                feature for feature in features
                if feature not in df.columns
            ]

            if missing:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing)
                )

            elif len(df) == 0:

                st.warning(
                    "The uploaded CSV is empty."
                )

            else:

                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )

                if st.button(
                    "Run Bulk Account Screening",
                    type="primary"
                ):

                    try:

                        with st.spinner(
                            "Analyzing all uploaded accounts..."
                        ):

                            results = predict_accounts(df)

                        fake_count = int(
                            (results["predicted_class"] == 1).sum()
                        )

                        genuine_count = int(
                            (results["predicted_class"] == 0).sum()
                        )

                        st.success(
                            "Bulk screening completed successfully!"
                        )

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Total Accounts",
                            f"{len(results):,}"
                        )

                        col2.metric(
                            "Potential Fake",
                            f"{fake_count:,}"
                        )

                        col3.metric(
                            "Potential Genuine",
                            f"{genuine_count:,}"
                        )

                        st.subheader(
                            "Prediction Distribution"
                        )

                        chart = pd.DataFrame({
                            "Category": [
                                "Potential fake",
                                "Potential genuine"
                            ],
                            "Accounts": [
                                fake_count,
                                genuine_count
                            ]
                        })

                        st.bar_chart(
                            chart.set_index("Category")
                        )

                        st.subheader(
                            "Detailed Results"
                        )

                        st.dataframe(
                            results,
                            use_container_width=True,
                            height=400
                        )

                        csv_output = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "Download Complete Results",
                            data=csv_output,
                            file_name="instagram_bulk_predictions.csv",
                            mime="text/csv"
                        )

                    except Exception as error:

                        st.error(
                            f"Bulk prediction failed: {error}"
                        )

        except Exception as error:

            st.error(
                f"Could not read uploaded CSV: {error}"
            )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Fake Social Intelligence v3 | Academic Research Prototype | "
    "Experimental Model Predictions"
)
