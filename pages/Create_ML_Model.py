import joblib
import streamlit as st

from pages.admin_utils import MODEL_PATH, get_embeddings, train_svm_from_csv

st.set_page_config(page_title="Train Ticket Classifier", page_icon="🧠")
st.title("🧠 Train & Evaluate SVM Ticket Classifier")
st.caption("Upload a labeled CSV (text, department) or use the included Tickets.csv.")

uploaded_csv = st.file_uploader("Upload training CSV (no header: text, department)", type=["csv"])
use_sample = st.checkbox("Use built-in Tickets.csv", value=uploaded_csv is None)

if st.button("Train & Save SVM Classifier", type="primary"):
    csv_source = uploaded_csv if uploaded_csv is not None else ("Tickets.csv" if use_sample else None)
    if csv_source is None:
        st.warning("Upload a CSV or select Tickets.csv.")
    else:
        with st.spinner("Generating FastEmbed vectors and training SVM..."):
            emb = get_embeddings()
            clf, acc, count = train_svm_from_csv(csv_source, emb)
            joblib.dump(clf, MODEL_PATH)
        st.success(f"Trained on {count} tickets! Validation accuracy: **{acc * 100:.1f}%** (saved to `{MODEL_PATH}`).")

        sample = "Rude driver with scary driving"
        pred = clf.predict([emb.embed_query(sample)])[0]
        st.info(f"Sample check (`{sample}`) → Predicted department: **{pred}**")
