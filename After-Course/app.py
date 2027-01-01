"""Demo: type a comment about the flu vaccine and see the predicted sentiment."""
import streamlit as st

from model import NAMES, train


@st.cache_resource
def get_model():
    return train()[0]


st.title("Flu Vaccine Sentiment Demo")
st.write("Write a comment in English about the flu vaccine.")

text = st.text_area("Comment")

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please write a comment first.")
    else:
        label = int(get_model().predict([text])[0])
        show = {-1: st.error, 0: st.info, 1: st.success}[label]
        show(f"Predicted sentiment: {NAMES[label]}")

st.caption("This is a student model with about 72% test accuracy, so it can be wrong. "
           "It is not medical advice.")
