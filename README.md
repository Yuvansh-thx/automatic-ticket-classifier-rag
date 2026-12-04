# Automatic Ticket Classification & Policy Assistant

Multi-page Streamlit app combining **RAG over company policy PDFs** (HR, IT, Transportation) with a **scikit-learn SVM classifier** trained on text embeddings to route support tickets automatically.

## Features
- **Main Page (`app.py`):** Answers questions from policy PDFs (`Documents/*.pdf`) using local **FAISS + FastEmbed**, or classifies & routes tickets to **HR**, **IT**, or **Transportation**.
- **Load Data Store (`pages/Load_Data_Store.py`):** Upload additional PDFs into the local FAISS index.
- **Create ML Model (`pages/Create_ML_Model.py`):** Train and evaluate the SVM classifier on `Tickets.csv` or any custom labeled CSV.
- **Pending Tickets (`pages/Pending_tickets.py`):** View tickets routed to each department queue.

## Run Locally
```bash
ollama pull qwen2.5:1.5b
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
