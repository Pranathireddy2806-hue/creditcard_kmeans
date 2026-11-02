import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path

from model import (
    load_data,
    feature_engineering,
    preprocess_data,
    elbow_method,
    apply_kmeans,
    evaluate_model,
    apply_pca,
)


def describe_segments(data, labels):
    feature_names = {
        "BALANCE": ("High-balance cardholders", "Low-balance cardholders"),
        "PURCHASES": ("High-spend shoppers", "Low-spend shoppers"),
        "CASH_ADVANCE": ("Cash-advance users", "Low cash-advance users"),
        "PURCHASES_FREQUENCY": ("Frequent shoppers", "Occasional shoppers"),
        "PRC_FULL_PAYMENT": ("Full-payment regulars", "Rare full-payers"),
        "CREDIT_UTILIZATION": (
            "High-utilization cardholders",
            "Low-utilization cardholders",
        ),
    }
    profiles = data.assign(CLUSTER=labels).groupby("CLUSTER").mean()
    segment_names = {}
    used_names = set()

    for cluster_id, profile in profiles.iterrows():
        differences = []
        for feature, names in feature_names.items():
            if feature not in data.columns:
                continue
            spread = data[feature].std()
            if not spread or pd.isna(spread):
                continue
            difference = (profile[feature] - data[feature].mean()) / spread
            label = names[0] if difference > 0 else names[1]
            differences.append((abs(difference), label))

        differences.sort(reverse=True)
        name = next(
            (label for strength, label in differences if strength >= 0.25 and label not in used_names),
            "Balanced cardholders",
        )
        if name in used_names:
            name = f"Distinct spending mix {cluster_id + 1}"
        used_names.add(name)
        segment_names[cluster_id] = name

    return segment_names


st.set_page_config(
    page_title="CardScope | Customer Insights",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #17213b;
        --muted: #75809a;
        --purple: #7657f6;
        --teal: #24c7b5;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(118, 87, 246, .10), transparent 34%),
            radial-gradient(ellipse at 93% 8%, rgba(36, 199, 181, .10), transparent 28%),
            #f5f6fb;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: linear-gradient(165deg, #191d3a 0%, #27204f 100%);
    }
    [data-testid="stSidebar"] * { color: #f4f3ff; }
    [data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
        background: #5ee3d1;
    }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.16); }
    .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: var(--ink); font-family: 'Manrope', sans-serif; }
    h2 { letter-spacing: -.035em; }
    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #eceefa;
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: 0 8px 26px rgba(37, 43, 82, .045);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-weight: 600; }
    [data-testid="stMetricValue"] { color: var(--ink); font-family: 'Manrope', sans-serif; }
    [data-testid="stTabs"] [role="tablist"] {
        gap: 8px;
        border-bottom: 1px solid #e6e8f2;
    }
    [data-testid="stTabs"] button[role="tab"] {
        border-radius: 11px 11px 0 0;
        padding: 12px 18px;
        color: #66708a;
        font-weight: 700;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #6245e8;
        background: #efedff;
    }
    [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
        border-radius: 16px;
        overflow: hidden;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 34px 38px;
        margin-bottom: 24px;
        border-radius: 24px;
        color: white;
        background: linear-gradient(115deg, #222044 0%, #493b9d 58%, #7657f6 100%);
        box-shadow: 0 18px 42px rgba(74, 59, 157, .20);
    }
    .hero:after {
        content: '✦';
        position: absolute;
        right: 7%;
        top: -50px;
        color: rgba(255,255,255,.12);
        font-size: 210px;
        line-height: 1;
    }
    .hero h1 {
        color: white;
        margin: 0 0 8px 0;
        font-size: clamp(2rem, 4vw, 3rem);
        letter-spacing: -.055em;
    }
    .hero p { color: #e4e0ff; margin: 0; font-size: 1.05rem; }
    .eyebrow {
        color: #a9ffef;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    .section-note { color: var(--muted); margin-top: -10px; margin-bottom: 20px; }
    .sidebar-brand { font: 800 1.35rem 'Manrope', sans-serif; letter-spacing: -.04em; }
    .sidebar-caption { color: #c4c0e8 !important; font-size: .88rem; line-height: 1.55; }
    .dataset-badge {
        display: inline-block;
        padding: 7px 11px;
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 999px;
        background: rgba(255,255,255,.09);
        color: #e9e6ff;
        font-size: .78rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    '<div class="sidebar-brand">✦ CardScope</div>'
    '<p class="sidebar-caption">Explore customer spending patterns and discover meaningful segments.</p>',
    unsafe_allow_html=True,
)
st.sidebar.divider()
st.sidebar.markdown(
    '<span class="dataset-badge">● Credit Card Dataset for Clustering</span>',
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    '<p class="sidebar-caption">The dashboard is configured for the project dataset. '
    'No other dataset can be selected or uploaded.</p>',
    unsafe_allow_html=True,
)

project_dir = Path(__file__).resolve().parent
dataset_candidates = (
    project_dir / "CC GENERAL.csv",
    project_dir / "CC_GENERAL.csv",
    project_dir / "data" / "CC GENERAL.csv",
    project_dir / "data" / "CC_GENERAL.csv",
)
data_path = next((path for path in dataset_candidates if path.is_file()), None)

if data_path is None:
    expected_path = project_dir / "CC GENERAL.csv"
    st.error(f"Credit card dataset not found. Place the project dataset at `{expected_path}`.")
    st.stop()

df, data, customer_ids = load_data(data_path)
data = feature_engineering(data)

if data.empty or data.shape[1] == 0:
    st.error("The credit card dataset does not contain usable numeric features.")
    st.stop()

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Customer intelligence · powered by K-Means</div>
        <h1>Know your cardholders.</h1>
        <p>Turn everyday credit activity into clear, actionable customer segments.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    control_col, current_col = st.columns([1.5, 1], vertical_alignment="center")
    with control_col:
        number_of_clusters = st.slider(
            "How many customer groups should K-Means create?",
            min_value=2,
            max_value=8,
            value=4,
            help="Move the slider to recluster all customers. The charts and group sizes update automatically.",
            key="number_of_clusters",
        )
    with current_col:
        st.metric("Currently creating", f"{number_of_clusters} groups")
        st.caption("Move the slider to instantly compare a different number of groups.")

scaled_data = preprocess_data(data)
elbow_df = elbow_method(scaled_data)
labels = apply_kmeans(scaled_data, number_of_clusters)
result = data.copy()
result.insert(0, "CUSTOMER_ID", customer_ids.values)
result["CLUSTER"] = labels
segment_names = describe_segments(data, labels)
segment_labels = {
    cluster_id: f"Group {cluster_id + 1} · {name}"
    for cluster_id, name in segment_names.items()
}
result["SEGMENT"] = result["CLUSTER"].map(segment_labels)
score = evaluate_model(scaled_data, labels)
pca_df, explained_variance = apply_pca(scaled_data, labels)
pca_df["Cluster"] = pca_df["Cluster"].astype(int).map(segment_labels)

st.markdown("### Your portfolio at a glance")
st.markdown(
    '<p class="section-note">A live snapshot of the credit card customer dataset.</p>',
    unsafe_allow_html=True,
)
metric_cols = st.columns(4)
metric_cols[0].metric("Customers", f"{len(data):,}", "profiles analyzed")
metric_cols[1].metric("Behavior signals", len(data.columns), "features in model")
metric_cols[2].metric("Customer groups", number_of_clusters, "K-Means segments")
metric_cols[3].metric("Silhouette score", f"{score:.3f}", "segment quality")

overview_tab, behavior_tab, segments_tab, customer_tab = st.tabs(
    ["✦ Overview", "◉ Spending patterns", "◎ Customer segments", "⌕ Find a customer"]
)

with overview_tab:
    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        st.subheader("A quick look at the data")
        st.caption("First 10 customer records from the project dataset.")
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)
    with right:
        st.subheader("What shapes the segments?")
        st.caption("Strong relationships between customer behavior signals.")
        corr = data.corr()
        fig = px.imshow(
            corr,
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale=["#f1edff", "#9d8af8", "#40317e"],
            zmin=-1,
            zmax=1,
        )
        fig.update_layout(
            height=440,
            margin=dict(l=8, r=8, t=8, b=8),
            coloraxis_colorbar=dict(title="Correlation"),
            font=dict(color="#5f6880"),
        )
        st.plotly_chart(fig, use_container_width=True)
    with st.expander("Explore the statistical summary"):
        st.dataframe(data.describe().T, use_container_width=True)

with behavior_tab:
    st.subheader("How customers use their cards")
    st.markdown(
        '<p class="section-note">Choose a signal to explore its distribution across the portfolio.</p>',
        unsafe_allow_html=True,
    )
    eda_columns = [
        "BALANCE",
        "PURCHASES",
        "CASH_ADVANCE",
        "CREDIT_LIMIT",
        "PAYMENTS",
        "PURCHASES_FREQUENCY",
    ]
    available_columns = [column for column in eda_columns if column in data.columns]
    if available_columns:
        selected_column = st.selectbox("Explore a behavior signal", available_columns)
        fig = px.histogram(
            data,
            x=selected_column,
            nbins=45,
            color_discrete_sequence=["#7657f6"],
            title=f"{selected_column.replace('_', ' ').title()} distribution",
        )
        fig.update_traces(marker_line_width=0, opacity=0.88)
        fig.update_layout(
            height=420,
            bargap=0.08,
            margin=dict(l=16, r=16, t=60, b=16),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title=selected_column.replace("_", " ").title(),
            yaxis_title="Number of customers",
            font=dict(color="#68728b"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No supported spending signals were found in the dataset.")

with segments_tab:
    st.subheader(f"K-Means is making {number_of_clusters} customer groups")
    st.markdown(
        '<p class="section-note">Each dot is a customer. Explore the map, compare group sizes, and change the slider above to recluster.</p>',
        unsafe_allow_html=True,
    )
    cluster_counts = result["CLUSTER"].value_counts().sort_index()
    st.markdown("#### Customers in each group")
    group_columns = st.columns(4)
    for index, (cluster_id, customer_count) in enumerate(cluster_counts.items()):
        group_columns[index % 4].metric(
            segment_labels[cluster_id],
            f"{customer_count:,}",
            f"{customer_count / len(result):.1%} of customers",
        )

    elbow_col, score_col = st.columns([1.25, 0.75], gap="large")
    with elbow_col:
        fig = px.line(
            elbow_df,
            x="Number of Clusters",
            y="Inertia",
            markers=True,
            color_discrete_sequence=["#7657f6"],
            title="Find a useful number of groups",
        )
        fig.add_vline(
            x=number_of_clusters,
            line_dash="dot",
            line_color="#24b8a8",
            annotation_text=f"{number_of_clusters} selected",
            annotation_position="top",
        )
        fig.update_layout(
            height=360,
            margin=dict(l=16, r=16, t=60, b=16),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#68728b"),
        )
        st.plotly_chart(fig, use_container_width=True)
    with score_col:
        st.markdown("#### Segment quality")
        st.metric("Silhouette score", f"{score:.3f}")
        st.caption("Scores closer to 1 indicate more clearly separated groups.")
        st.metric("Variance shown in map", f"{explained_variance:.1f}%")
        st.caption("Share of the customer behavior variation shown by the two PCA dimensions.")

    scatter_col, count_col = st.columns([1.25, 0.75], gap="large")
    with scatter_col:
        fig = px.scatter(
            pca_df,
            x="PCA 1",
            y="PCA 2",
            color="Cluster",
            color_discrete_sequence=["#7657f6", "#24b8a8", "#ff9f68", "#e66ca8", "#5a9df0", "#cfb14b", "#8d7ce2", "#58b984"],
            opacity=0.72,
            title="Customer map · PCA",
            hover_data={"Cluster": True, "PCA 1": ":.2f", "PCA 2": ":.2f"},
        )
        fig.update_layout(
            height=440,
            margin=dict(l=16, r=16, t=60, b=16),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#68728b"),
            legend_title_text="Group",
        )
        st.plotly_chart(fig, use_container_width=True)
    with count_col:
        count_df = pd.DataFrame(
            {
                "Group": [segment_labels[cluster_id] for cluster_id in cluster_counts.index],
                "Customers": cluster_counts.values,
            }
        )
        fig = px.bar(
            count_df,
            x="Group",
            y="Customers",
            color="Group",
            color_discrete_sequence=["#7657f6", "#24b8a8", "#ff9f68", "#e66ca8", "#5a9df0", "#cfb14b", "#8d7ce2", "#58b984"],
            title="Customers in each group",
        )
        fig.update_layout(
            height=440,
            showlegend=False,
            margin=dict(l=16, r=16, t=60, b=16),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#68728b"),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("What makes each group different?")
    profile_columns = [
        column
        for column in [
            "BALANCE",
            "PURCHASES",
            "CASH_ADVANCE",
            "CREDIT_LIMIT",
            "PURCHASES_FREQUENCY",
            "PRC_FULL_PAYMENT",
            "CREDIT_UTILIZATION",
        ]
        if column in result.columns
    ]
    cluster_profile = (
        result.groupby("SEGMENT")[profile_columns]
        .mean()
        .round(2)
    )
    st.dataframe(cluster_profile, use_container_width=True)

with customer_tab:
    st.subheader("Look up a customer")
    st.markdown(
        '<p class="section-note">Enter a customer ID to see their behavior profile and assigned group.</p>',
        unsafe_allow_html=True,
    )
    customer_search = st.text_input("Customer ID", placeholder="For example, C10001")
    if customer_search:
        customer_match = result[
            result["CUSTOMER_ID"].astype(str).str.strip().str.casefold()
            == customer_search.strip().casefold()
        ]
        if not customer_match.empty:
            customer_row = customer_match.iloc[0]
            st.success(f"Customer found · {customer_row['SEGMENT']}")
            display_cols = st.columns(4)
            for index, column in enumerate(
                ["BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT"]
            ):
                if column in customer_match.columns:
                    display_cols[index].metric(
                        column.replace("_", " ").title(),
                        f"{customer_row[column]:,.2f}",
                    )
            st.dataframe(customer_match, use_container_width=True, hide_index=True)
        else:
            st.warning("No customer with that ID was found. Check the ID and try again.")

    st.divider()
    st.subheader("Take your segments with you")
    st.caption("Download the customer profiles with their assigned group.")
    csv_data = result.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="↓  Download customer segments",
        data=csv_data,
        file_name="customer_segments.csv",
        mime="text/csv",
        type="primary",
    )

st.divider()
st.caption("CardScope · Credit Card Customer Segmentation · K-Means + PCA")
