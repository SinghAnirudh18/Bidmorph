import streamlit as st
import requests

API_URL = "http://localhost:8000/generate"

st.set_page_config(
    page_title="BidMorph",
    layout="wide"
)

st.title("BidMorph")

st.subheader(
    "AI-Powered Ad Generation + Bid Optimization"
)

product = st.text_input(
    "Product Name"
)

description = st.text_area(
    "Product Description"
)

audience = st.text_input(
    "Target Audience"
)

budget = st.slider(
    "Budget Remaining",
    0,
    1000,
    100
)

ctr = st.slider(
    "Historical CTR",
    0.0,
    0.2,
    0.05
)

if st.button("Generate Ad"):

    with st.spinner("Generating..."):

        response = requests.post(
            API_URL,
            json={
                "product_name": product,
                "product_description": description,
                "target_audience": audience,
                "budget_remaining": budget,
                "historical_ctr": ctr
            }
        )

        data = response.json()

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Recommended Bid",
                f"${data['bid_price']}"
            )

            st.metric(
                "Confidence",
                f"{round(data['confidence']*100)}%"
            )

            st.text_area(
                "Generated Prompt",
                data["prompt"],
                height=250
            )

        with col2:

            st.image(
                data["image_path"],
                caption="Generated Advertisement"
            )