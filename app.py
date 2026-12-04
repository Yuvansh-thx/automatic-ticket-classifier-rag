import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from user_utils import (
    build_llm,
    build_or_load_policy_index,
    get_embeddings,
    get_policy_answer,
    predict_department,
)

load_dotenv()

LOCAL_MODELS = ["qwen2.5:1.5b", "llama3.2:1b"]
CLOUD_PRESETS = {
    "Groq (Free tier available)": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.1-8b-instant",
        "suggested_models": ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "suggested_models": ["gpt-4o-mini", "gpt-4o"],
    },
    "Google Gemini (OpenAI endpoint)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.0-flash",
        "suggested_models": ["gemini-2.0-flash", "gemini-2.5-flash"],
    },
    "Custom OpenAI-Compatible": {"base_url": "", "default_model": "", "suggested_models": []},
}


def get_setting(key: str, default: str = "") -> str:
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return default


@st.cache_data(ttl=120, show_spinner=False)
def fetch_cloud_models(api_key: str, base_url: str) -> list[str]:
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    return sorted(m.id for m in client.models.list().data if getattr(m, "id", None))


@st.cache_resource(show_spinner=False)
def cached_embeddings():
    return get_embeddings()


st.set_page_config(page_title="Automatic Ticket Classifier", page_icon="🎫", layout="wide")

for key in ("HR_tickets", "IT_tickets", "Transport_tickets"):
    if key not in st.session_state:
        st.session_state[key] = []
if "last_ticket_query" not in st.session_state:
    st.session_state.last_ticket_query = ""
if "last_ticket_answer" not in st.session_state:
    st.session_state.last_ticket_answer = ""
if "last_ticket_docs" not in st.session_state:
    st.session_state.last_ticket_docs = []

st.title("🎫 Automatic Ticket Classification & Policy Assistant")
st.caption(
    "Ask a question against company policy PDFs (local FAISS RAG), or classify & route a support ticket "
    "to HR, IT, or Transportation using an SVM classifier."
)

default_provider = get_setting("LLM_PROVIDER", "Ollama (Local / Remote)")
provider_options = ["Ollama (Local / Remote)", "Cloud API (OpenAI-Compatible)"]
provider_index = provider_options.index(default_provider) if default_provider in provider_options else 0

with st.sidebar:
    st.subheader("Model Settings")
    provider = st.radio("Provider", provider_options, index=provider_index)
    api_key = ""
    if provider == "Ollama (Local / Remote)":
        default_model = get_setting("OLLAMA_MODEL", "qwen2.5:1.5b")
        idx = LOCAL_MODELS.index(default_model) if default_model in LOCAL_MODELS else 0
        selected_model = st.selectbox("Ollama Model", LOCAL_MODELS, index=idx)
        custom_model = st.text_input("Or custom Ollama model", value="")
        model_name = custom_model.strip() or selected_model
        base_url = st.text_input("Ollama Base URL", value=get_setting("OLLAMA_BASE_URL", "http://localhost:11434"))
    else:
        preset_name = st.selectbox("Cloud Provider Preset", list(CLOUD_PRESETS.keys()))
        preset = CLOUD_PRESETS[preset_name]
        base_url = st.text_input(
            "API Base URL",
            value=get_setting("OPENAI_BASE_URL", "") or preset["base_url"],
            key=f"base_url_{preset_name}",
        )
        api_key = st.text_input("API Key", value=get_setting("OPENAI_API_KEY", ""), type="password")
        available_models = list(preset["suggested_models"])
        if api_key.strip():
            try:
                live = fetch_cloud_models(api_key.strip(), base_url.strip())
                if live:
                    available_models = live
            except Exception:
                pass
        default_cloud = get_setting("CLOUD_MODEL", "") or preset["default_model"]
        if available_models:
            idx = available_models.index(default_cloud) if default_cloud in available_models else 0
            selected_cloud = st.selectbox("Model", available_models, index=idx, key=f"sel_{preset_name}")
            custom_cloud = st.text_input("Or custom model ID", value="", key=f"cust_{preset_name}")
            model_name = custom_cloud.strip() or selected_cloud
        else:
            model_name = st.text_input("Model Name", value=default_cloud, key=f"mod_{preset_name}")

with st.form("ticket_form"):
    user_input = st.text_input(
        "Describe your question or issue:",
        placeholder="e.g., My laptop won't connect to VPN, or How many days of annual leave do we get?",
    )
    c1, c2 = st.columns(2)
    ask_btn = c1.form_submit_button("🔍 Search Policy Answer", type="primary", use_container_width=True)
    classify_btn = c2.form_submit_button("📨 Classify & Submit Ticket Only", use_container_width=True)

if ask_btn and user_input.strip():
    if provider != "Ollama (Local / Remote)" and not api_key.strip():
        st.warning("Please enter an API key in the sidebar or Secrets.")
    else:
        try:
            with st.spinner("Searching policy docs and generating answer..."):
                emb = cached_embeddings()
                vs = build_or_load_policy_index(emb)
                llm = build_llm(provider, model_name.strip(), 0.0, base_url.strip(), api_key.strip())
                answer, docs = get_policy_answer(vs, user_input.strip(), llm)
                st.session_state.last_ticket_query = user_input.strip()
                st.session_state.last_ticket_answer = answer
                st.session_state.last_ticket_docs = docs
        except Exception as exc:
            st.error(f"Policy search failed: {exc}")

if st.session_state.last_ticket_answer:
    st.subheader("Policy Assistant Answer:")
    st.write(st.session_state.last_ticket_answer)
    with st.expander("Matched Policy Excerpts"):
        for d in st.session_state.last_ticket_docs:
            st.markdown(f"**Source:** `{d.metadata.get('source', 'Policy')}`")
            st.caption(d.page_content[:500])

    if st.button("Still need help? Submit & Route as Support Ticket"):
        emb = cached_embeddings()
        dept = predict_department(st.session_state.last_ticket_query, emb)
        if dept == "HR":
            st.session_state.HR_tickets.append(st.session_state.last_ticket_query)
        elif dept == "IT":
            st.session_state.IT_tickets.append(st.session_state.last_ticket_query)
        else:
            st.session_state.Transport_tickets.append(st.session_state.last_ticket_query)
        st.success(f"Ticket routed to **{dept}**! View it in the **Pending tickets** page.")

if classify_btn and user_input.strip():
    emb = cached_embeddings()
    dept = predict_department(user_input.strip(), emb)
    if dept == "HR":
        st.session_state.HR_tickets.append(user_input.strip())
    elif dept == "IT":
        st.session_state.IT_tickets.append(user_input.strip())
    else:
        st.session_state.Transport_tickets.append(user_input.strip())
    st.success(f"Ticket classified and routed to **{dept}**! View it in **Pending tickets**.")
