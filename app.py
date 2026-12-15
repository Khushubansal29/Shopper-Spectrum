from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent

# ==========================================
# CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
}

[data-testid="stMetricValue"] {
    color: #0D9488;
    font-weight: 700;
}

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    padding: 10px 20px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #DCE5E7;
}

.hero {
    background: linear-gradient(
        120deg, #134E4A, #0D9488
    );
    color: white;
    padding: 30px;
    border-radius: 16px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    margin: 0;
    font-size: 34px;
}

.hero p {
    color: #CCFBF1;
    margin-top: 8px;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():

    segmentation = joblib.load(
        BASE / "models/segmentation.joblib"
    )

    recommendation = joblib.load(
        BASE / "models/recommendations.joblib"
    )

    return segmentation, recommendation


try:
    seg, rec = load_models()

except Exception as e:
    st.error("Unable to load the trained models.")
    st.write(str(e))
    st.info("Run the Jupyter notebook first.")
    st.stop()

# ==========================================
# SEGMENT COLORS AND BUSINESS STRATEGIES
# ==========================================

COLORS = {
    "High-Value": "#0D9488",
    "Regular": "#3B82F6",
    "Occasional": "#F59E0B",
    "At-Risk": "#EF4444"
}

STRATEGIES = {
    "High-Value": {
        "description": (
            "Frequent and valuable customers "
            "with strong purchasing behavior."
        ),
        "actions": [
            "Offer exclusive loyalty rewards.",
            "Provide early access to new products.",
            "Introduce premium membership benefits."
        ]
    },

    "Regular": {
        "description": (
            "Steady customers with consistent "
            "purchase behavior."
        ),
        "actions": [
            "Offer personalized recommendations.",
            "Encourage cross-selling.",
            "Introduce repeat-purchase rewards."
        ]
    },

    "Occasional": {
        "description": (
            "Customers who purchase infrequently "
            "and have relatively low spending."
        ),
        "actions": [
            "Provide limited-time discounts.",
            "Offer product bundles.",
            "Encourage a second or repeat purchase."
        ]
    },

    "At-Risk": {
        "description": (
            "Customers who have not purchased "
            "for a relatively long time."
        ),
        "actions": [
            "Launch reactivation campaigns.",
            "Send personalized win-back offers.",
            "Collect feedback about inactivity."
        ]
    }
}

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🛒 Shopper Spectrum")

    st.caption("E-COMMERCE INTELLIGENCE")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "👥 Customer Segmentation",
            "🛍️ Product Recommendations"
        ]
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Segmentation:** K-Means")
    st.write("**Features:** RFM Analysis")
    st.write("**Recommendation:** Collaborative Filtering")
    st.write("**Similarity:** Cosine Similarity")

    st.divider()

    st.success("Machine learning models loaded")

    st.caption("Shopper Spectrum | ML Project")

# ==========================================
# HOME DASHBOARD
# ==========================================

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>Retail Analytics Dashboard</h1>
        <p>Understand customers. Discover products.
        Make data-driven decisions.</p>
    </div>
    """, unsafe_allow_html=True)

    profile = seg["profile"].copy()

    profile_df = profile.rename_axis(
        "Segment"
    ).reset_index()

    scores = seg["scores"]

    total_customers = int(
        profile["Customers"].sum()
    )

    total_products = len(rec["products"])

    final_k = len(seg["labels"])

    silhouette = scores.loc[
        scores["k"] == final_k,
        "Silhouette"
    ].iloc[0]

    # KPI cards

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    c2.metric(
        "Unique Products",
        f"{total_products:,}"
    )

    c3.metric(
        "Customer Segments",
        final_k
    )

    c4.metric(
        "Silhouette Score",
        f"{silhouette:.3f}"
    )

    st.divider()

    # Customer analytics charts

    left, right = st.columns(2)

    with left:

        st.subheader("Customer Distribution")

        fig = px.pie(
            profile_df,
            names="Segment",
            values="Customers",
            hole=0.55,
            color="Segment",
            color_discrete_map=COLORS
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent"
        )

        fig.update_layout(
            margin=dict(t=20, b=20, l=10, r=10),
            legend=dict(orientation="h"),
            height=370
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Average Customer Expenditure")

        fig = px.bar(
            profile_df.sort_values("Monetary"),
            x="Monetary",
            y="Segment",
            orientation="h",
            color="Segment",
            color_discrete_map=COLORS,
            text_auto=".2f"
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Average Spending",
            yaxis_title="",
            height=370,
            margin=dict(t=20, b=20)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Customer segment profiles

    st.subheader("Customer Segment Profiles")

    st.dataframe(
        profile.round(2),
        use_container_width=True
    )

    # Dynamic business insights

    st.subheader("Key Business Insights")

    largest_segment = profile["Customers"].idxmax()

    largest_percentage = (
        profile.loc[largest_segment, "Customers"]
        / total_customers * 100
    )

    highest_spending = profile["Monetary"].idxmax()

    c1, c2 = st.columns(2)

    with c1:
        st.info(
            f"**Largest customer segment:** "
            f"{largest_segment} represents "
            f"{largest_percentage:.1f}% "
            f"of all customers."
        )

    with c2:
        st.success(
            f"**Highest spending segment:** "
            f"{highest_spending}, with an average "
            f"expenditure of "
            f"{profile.loc[highest_spending, 'Monetary']:,.2f}."
        )

    # Model evaluation

    st.divider()

    st.subheader("Clustering Model Evaluation")

    left, right = st.columns(2)

    with left:

        fig = px.line(
            scores,
            x="k",
            y="Inertia",
            markers=True,
            title="Elbow Method"
        )

        fig.update_traces(
            line_color="#0D9488"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.line(
            scores,
            x="k",
            y="Silhouette",
            markers=True,
            title="Silhouette Score Comparison"
        )

        fig.update_traces(
            line_color="#3B82F6"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    best_k = int(
        scores.loc[
            scores["Silhouette"].idxmax(),
            "k"
        ]
    )

    st.caption(
        f"K={best_k} achieved the highest silhouette "
        f"score. K={final_k} was retained for "
        f"business-oriented customer segmentation."
    )

    with st.expander("View Model Evaluation Table"):

        st.dataframe(
            scores.round(4),
            use_container_width=True
        )

    # Download customer segmentation results

    st.divider()

    st.subheader("Export Customer Insights")

    csv_path = BASE / "models/customer_segments.csv"

    if csv_path.exists():

        st.download_button(
            label="📥 Download Customer Segmentation CSV",
            data=csv_path.read_bytes(),
            file_name="customer_segments.csv",
            mime="text/csv"
        )

    else:
        st.warning("Customer segmentation CSV not found.")

# ==========================================
# CUSTOMER SEGMENTATION PAGE
# ==========================================

elif page == "👥 Customer Segmentation":

    st.markdown("""
    <div class="hero">
        <h1>Customer Segmentation</h1>
        <p>Identify customer behavior using
        Recency, Frequency and Monetary analysis.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):

        st.subheader("Enter Customer Information")

        c1, c2, c3 = st.columns(3)

        with c1:

            r = st.number_input(
                "Recency (days)",
                min_value=0,
                value=30,
                step=1,
                help="Days since the last purchase."
            )

        with c2:

            f = st.number_input(
                "Frequency (orders)",
                min_value=1,
                value=5,
                step=1,
                help="Number of distinct purchases."
            )

        with c3:

            m = st.number_input(
                "Monetary (total spend)",
                min_value=0.01,
                value=500.0,
                step=100.0,
                help="Total historical expenditure."
            )

        predict = st.button(
            "Predict Customer Segment",
            type="primary",
            use_container_width=True
        )

    if predict:

        customer = pd.DataFrame(
            [[r, f, m]],
            columns=[
                "Recency",
                "Frequency",
                "Monetary"
            ]
        )

        # Same preprocessing used during training

        customer_log = np.log1p(customer)

        customer_scaled = seg[
            "scaler"
        ].transform(customer_log)

        cluster = int(
            seg["model"].predict(
                customer_scaled
            )[0]
        )

        segment = seg["labels"][cluster]

        color = COLORS[segment]

        st.markdown(f"""
        <div style="
            background:{color}12;
            border:1px solid {color};
            border-left:6px solid {color};
            padding:25px;
            border-radius:12px;
            margin-top:20px;
            margin-bottom:20px;
        ">
            <p style="color:{color};
                font-weight:600;">
                PREDICTED CUSTOMER SEGMENT
            </p>
            <h1 style="color:{color};
                margin:0;">
                {segment}
            </h1>
            <p>Cluster ID: {cluster}</p>
        </div>
        """, unsafe_allow_html=True)

        st.write(
            STRATEGIES[segment]["description"]
        )

        st.subheader("Recommended Marketing Strategy")

        for action in STRATEGIES[segment]["actions"]:
            st.write(f"✓ {action}")

        st.divider()

        st.subheader("Comparison with Segment Average")

        average = seg["profile"].loc[segment]

        comparison = pd.DataFrame({
            "Feature": [
                "Recency",
                "Frequency",
                "Monetary"
            ],
            "Customer Input": [r, f, m],
            "Segment Average": [
                average["Recency"],
                average["Frequency"],
                average["Monetary"]
            ]
        })

        st.dataframe(
            comparison.round(2),
            hide_index=True,
            use_container_width=True
        )

    with st.expander("Understanding RFM Analysis"):

        st.write(
            "**Recency:** Days since the customer's "
            "last purchase. Lower values generally "
            "indicate more recent engagement."
        )

        st.write(
            "**Frequency:** Number of distinct "
            "purchase transactions."
        )

        st.write(
            "**Monetary:** Total amount spent "
            "by the customer."
        )

# ==========================================
# PRODUCT RECOMMENDATION PAGE
# ==========================================

else:

    st.markdown("""
    <div class="hero">
        <h1>Product Recommendations</h1>
        <p>Discover related products based on
        historical customer purchase patterns.</p>
    </div>
    """, unsafe_allow_html=True)

    products = rec["products"]

    query = st.text_input(
        "Search for a product",
        placeholder="Example: WHITE HANGING HEART"
    )

    matches = [
        product
        for product in products
        if query.strip().upper() in product
    ]

    if not matches:

        st.warning(
            "No matching product found. "
            "Please try a different product name."
        )

    else:

        st.caption(
            f"{len(matches):,} matching products"
        )

        selected = st.selectbox(
            "Select a product",
            matches
        )

        if st.button(
            "Get Recommendations",
            type="primary",
            use_container_width=True
        ):

            index = products.get_loc(selected)

            distances, indices = (
                rec["neighbors"].kneighbors(
                    rec["matrix"][index],
                    n_neighbors=min(
                        6, len(products)
                    )
                )
            )

            recommendations = []

            for distance, item_index in zip(
                distances[0],
                indices[0]
            ):

                similarity = float(1 - distance)

                if (
                    item_index != index
                    and similarity > 1e-10
                ):

                    recommendations.append(
                        (
                            products[item_index],
                            similarity
                        )
                    )

            recommendations = recommendations[:5]

            st.divider()

            st.subheader("Recommended for You")

            st.caption(
                f"Products related to: {selected}"
            )

            for rank, (product, score) in enumerate(
                recommendations,
                start=1
            ):

                with st.container(border=True):

                    left, right = st.columns([4, 1])

                    with left:

                        st.markdown(
                            f"**{rank}. {product}**"
                        )

                        st.caption(
                            "Customer purchase similarity"
                        )

                    with right:

                        st.markdown(
                            f"**{score:.3f}**"
                        )

                    st.progress(
                        float(np.clip(score, 0, 1))
                    )

            if recommendations:

                result_df = pd.DataFrame(
                    recommendations,
                    columns=[
                        "Product",
                        "Cosine Similarity"
                    ]
                )

                st.download_button(
                    "📥 Download Recommendations",
                    data=result_df.to_csv(index=False),
                    file_name="recommendations.csv",
                    mime="text/csv"
                )

            if len(recommendations) < 5:

                st.info(
                    "Fewer than five products have "
                    "positive purchase similarity."
                )

    with st.expander(
        "How does the recommendation system work?"
    ):

        st.write(
            "The system uses item-based collaborative "
            "filtering. Products purchased by similar "
            "groups of customers receive higher "
            "cosine similarity scores."
        )

        st.latex(
            r"\text{Similarity}(A,B)"
            r"=\frac{A\cdot B}{\|A\|\|B\|}"
        )

        st.caption(
            "Similarity scores are not purchase "
            "probabilities or model accuracy."
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Shopper Spectrum © 2026 | "
    "Customer Intelligence and Product Discovery | "
    "Powered by Machine Learning"
)
