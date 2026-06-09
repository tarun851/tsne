import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import joblib

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# --------------------
# CONFIG
# --------------------

st.set_page_config(
    page_title="t-SNE Project",
    layout="wide"
)

st.title(
    "t-SNE Dimensionality Reduction"
)

# --------------------
# SAVE PATH
# --------------------

SAVE_DIR = "models/save"

os.makedirs(
    SAVE_DIR,
    exist_ok=True
)

MODEL_PATH = os.path.join(
    SAVE_DIR,
    "tsne_model.pkl"
)

# --------------------
# LOAD DATA
# --------------------

@st.cache_data
def load_data():

    iris = load_iris()

    return pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )

df = load_data()

# --------------------
# SIDEBAR
# --------------------

st.sidebar.header(
    "t-SNE Settings"
)

perplexity = st.sidebar.slider(
    "Perplexity",
    5,
    50,
    30
)

learning_rate = st.sidebar.slider(
    "Learning Rate",
    10,
    1000,
    200
)

# --------------------
# SCALE
# --------------------

scaler = StandardScaler()

scaled = scaler.fit_transform(
    df
)

# --------------------
# TRAIN
# --------------------

model = TSNE(
    n_components=2,
    perplexity=perplexity,
    learning_rate=learning_rate,
    random_state=42
)

embedding = model.fit_transform(
    scaled
)

joblib.dump(
    model,
    MODEL_PATH
)

projection = pd.DataFrame({
    "TSNE_1": embedding[:,0],
    "TSNE_2": embedding[:,1]
})

# --------------------
# TABS
# --------------------

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Dataset",
    "EDA",
    "Prediction",
    "Projection",
    "Visualization",
    "Saved Model"
])

# --------------------
# DATASET
# --------------------

with tab1:

    st.header(
        "Dataset"
    )

    st.dataframe(
        df
    )

    st.write(
        "Shape:",
        df.shape
    )

# --------------------
# EDA
# --------------------

with tab2:

    st.header(
        "EDA"
    )

    st.write(
        df.describe()
    )

    st.subheader(
        "Correlation"
    )

    st.dataframe(
        df.corr()
    )

# --------------------
# PREDICTION
# --------------------

with tab3:

    st.header(
        "Add New Sample"
    )

    values = []

    for col in df.columns:

        val = st.slider(
            col,
            float(df[col].min()),
            float(df[col].max()),
            float(df[col].mean())
        )

        values.append(
            val
        )

    if st.button(
        "Locate Point"
    ):

        sample = pd.DataFrame(
            [values],
            columns=df.columns
        )

        merged = pd.concat(
            [
                df,
                sample
            ],
            ignore_index=True
        )

        scaled_new = scaler.fit_transform(
            merged
        )

        temp = TSNE(
            n_components=2,
            perplexity=perplexity,
            learning_rate=learning_rate,
            random_state=42
        )

        output = temp.fit_transform(
            scaled_new
        )

        point = output[-1]

        st.success(
            "Embedding Created"
        )

        st.metric(
            "tSNE X",
            round(
                point[0],
                3
            )
        )

        st.metric(
            "tSNE Y",
            round(
                point[1],
                3
            )
        )

# --------------------
# PROJECTION
# --------------------

with tab4:

    st.header(
        "Embedded Dataset"
    )

    st.dataframe(
        projection
    )

    csv = projection.to_csv(
        index=False
    )

    st.download_button(
        "Download Projection",
        csv,
        "tsne_projection.csv"
    )

# --------------------
# VISUALIZATION
# --------------------

with tab5:

    st.header(
        "Visualization"
    )

    fig = plt.figure(
        figsize=(8,6)
    )

    plt.scatter(
        embedding[:,0],
        embedding[:,1]
    )

    plt.xlabel(
        "tSNE 1"
    )

    plt.ylabel(
        "tSNE 2"
    )

    plt.title(
        "t-SNE Visualization"
    )

    st.pyplot(
        fig
    )

# --------------------
# SAVE
# --------------------

with tab6:

    st.header(
        "Saved Model"
    )

    st.success(
        "Model Saved"
    )

    st.code(
        MODEL_PATH
    )

    st.write(
        os.path.exists(
            MODEL_PATH
        )
    )