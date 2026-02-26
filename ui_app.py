import streamlit as st
import requests

API = "http://api:8000"

st.set_page_config(page_title="Agent GenAI Platform", layout="wide")
st.title("📄 Agent GenAI Platform — RAG PDF Chat")

st.markdown("Upload a PDF → Index → Ask questions with citations")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1) Upload PDF")
    pdf = st.file_uploader("Choose PDF", type=["pdf"])
    if st.button("Upload"):
        if not pdf:
            st.error("Upload a PDF first.")
        else:
            files = {"file": (pdf.name, pdf.getvalue(), "application/pdf")}
            r = requests.post(f"{API}/upload", files=files)
            st.json(r.json())

with col2:
    st.subheader("2) Index Latest PDF")
    if st.button("Index"):
        r = requests.post(f"{API}/index")
        st.json(r.json())

st.divider()

st.subheader("3) Ask Question")
q = st.text_input("Question", "What is the document about?")
if st.button("Ask"):
    r = requests.post(f"{API}/ask", params={"question": q})
    data = r.json()
    st.write("### Answer")
    st.success(data.get("answer", "No answer"))
    st.write("### Sources")
    st.json(data.get("sources", []))