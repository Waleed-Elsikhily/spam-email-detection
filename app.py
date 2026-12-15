import streamlit as st
from model.predict import inference

st.set_page_config(
    page_title="Spam Email Detection",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Spam Email Detection")

st.markdown(
    "Detect spam emails using Machine Learning and NLP."
)

st.divider()

email = st.text_area(
    "Enter your email message:",
    height=250,
    placeholder="Paste or type your email here..."
)

if st.button("Analyze Email", type="primary",
             use_container_width=True):

    if not email.strip():
        st.warning("Please enter an email message.")

    else:
        result = inference(email)

        if result is None:
            st.warning("Please enter a meaningful message.")

        else:
            st.subheader("Detection Result")

            if result["is_spam"]:
                st.error("🚨 SPAM EMAIL DETECTED")
                st.write("This email may be unwanted or suspicious.")

            else:
                st.success("✅ HAM — LEGITIMATE EMAIL")
                st.write("This email appears to be legitimate.")

            with st.expander("View Preprocessed Text"):
                st.write(result["cleaned_text"])

st.divider()

st.sidebar.title("About the Project")

st.sidebar.write("Spam Email Detection System")

st.sidebar.markdown("""
**Technologies Used:**

- Python
- Machine Learning
- Natural Language Processing
- TF-IDF
- Support Vector Machine
- Streamlit
""")

st.caption("Spam Email Detection | Graduation Project")
