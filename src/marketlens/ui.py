"""Streamlit frontend for the MarketLens recommendation platform."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st


API_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="MarketLens",
    page_icon="🛍️",
    layout="wide",
)

st.title("MarketLens")
st.subheader("Intelligent Product Recommendation Platform")

st.markdown(
    "Generate personalized next-item recommendations using "
    "sequential, collaborative, and content-based signals."
)

st.divider()

with st.form("recommendation_form"):
    st.markdown("### Customer Interaction History")

    history_input = st.text_area(
        "Enter product IDs in chronological order",
        placeholder="9699_1725\n6146_341\n6146_341\n0_990",
        height=150,
    )

    col1, col2 = st.columns(2)

    with col1:
        prediction_time = st.text_input(
            "Prediction timestamp",
            value="2023-05-30T00:00:00",
            help="Use ISO 8601 format.",
        )

    with col2:
        top_k = st.slider(
            "Number of recommendations",
            min_value=1,
            max_value=20,
            value=10,
        )

    submitted = st.form_submit_button(
        "Generate Recommendations",
        type="primary",
    )


if submitted:
    # Accept product IDs separated by newlines or commas.
    history = [
        product_id.strip()
        for line in history_input.splitlines()
        for product_id in line.split(",")
        if product_id.strip()
    ]

    if not history:
        st.error("Enter at least one product ID.")
    else:
        payload = {
            "history": history,
            "prediction_time": prediction_time.strip(),
            "top_k": top_k,
        }

        request = Request(
            url=f"{API_URL}/recommendations",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with st.spinner("Generating recommendations..."):
                with urlopen(request, timeout=120) as response:
                    result = json.loads(response.read().decode("utf-8"))

            recommendations = result["recommendations"]

            st.success(
                f"Generated {result['count']} recommendations successfully."
            )

            st.markdown("### Recommended Products")

            if recommendations:
                frame = pd.DataFrame(recommendations)
                st.dataframe(
                    frame,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.warning("No recommendations were generated.")

        except HTTPError as exc:
            try:
                error_body = json.loads(exc.read().decode("utf-8"))
                message = error_body.get("detail", str(exc))
            except (ValueError, UnicodeDecodeError):
                message = str(exc)

            st.error(f"Recommendation API error ({exc.code}): {message}")

        except URLError:
            st.error(
                "Cannot connect to the recommendation API. "
                "Ensure FastAPI is running on port 8000."
            )

        except (KeyError, ValueError) as exc:
            st.error(f"Unexpected API response: {exc}")