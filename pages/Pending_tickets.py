import streamlit as st

st.set_page_config(page_title="Pending Tickets", page_icon="📋")
st.title("📋 Pending Department Tickets")

for key in ("HR_tickets", "IT_tickets", "Transport_tickets"):
    if key not in st.session_state:
        st.session_state[key] = []

tabs = st.tabs(
    [
        f"HR Support ({len(st.session_state['HR_tickets'])})",
        f"IT Support ({len(st.session_state['IT_tickets'])})",
        f"Transportation Support ({len(st.session_state['Transport_tickets'])})",
    ]
)

with tabs[0]:
    st.header("HR Support Tickets")
    if st.session_state["HR_tickets"]:
        for idx, ticket in enumerate(st.session_state["HR_tickets"], start=1):
            st.write(f"{idx}. {ticket}")
    else:
        st.info("No HR tickets submitted yet.")

with tabs[1]:
    st.header("IT Support Tickets")
    if st.session_state["IT_tickets"]:
        for idx, ticket in enumerate(st.session_state["IT_tickets"], start=1):
            st.write(f"{idx}. {ticket}")
    else:
        st.info("No IT tickets submitted yet.")

with tabs[2]:
    st.header("Transportation Support Tickets")
    if st.session_state["Transport_tickets"]:
        for idx, ticket in enumerate(st.session_state["Transport_tickets"], start=1):
            st.write(f"{idx}. {ticket}")
    else:
        st.info("No Transportation tickets submitted yet.")
