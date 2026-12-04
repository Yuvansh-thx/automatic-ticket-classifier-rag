import streamlit as st

from pages.admin_utils import add_pdf_to_policy_index, get_embeddings

st.set_page_config(page_title="Load Policy PDFs to FAISS", page_icon="📁")
st.title("📁 Add Policy PDFs to Local FAISS Store")
st.caption("Upload new HR, IT, or Transportation policy PDFs to index them locally.")

pdf = st.file_uploader("Upload a policy PDF", type=["pdf"])
if pdf is not None and st.button("Index PDF into FAISS", type="primary"):
    with st.spinner("Extracting text, chunking, and updating FAISS index..."):
        emb = get_embeddings()
        added = add_pdf_to_policy_index(pdf, emb)
    st.success(f"Added **{added}** chunks from `{pdf.name}` to the local FAISS policy store!")
