import streamlit as st
from studio.agent import graph
from langchain_core.messages import HumanMessage, AIMessage

# Configuration de la page
st.set_page_config(
    page_title="Agentic AI - TP5",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Agentic AI - LangGraph")

st.caption("Chatbot intelligent avec LangGraph, Ollama et Streamlit")

# Barre latérale
with st.sidebar:

    st.header("Configuration")

    st.success("Modèle : Qwen3:1.7b")

    st.info("Framework : LangGraph")

    if st.button("Nouvelle conversation"):
        st.session_state.messages = []
        st.rerun()

# Initialisation de la mémoire
if "messages" not in st.session_state:
    st.session_state.messages = []

# Affichage de l'historique
for message in st.session_state.messages:

    role = "user" if isinstance(
        message, HumanMessage
    ) else "assistant"

    with st.chat_message(role):
        st.markdown(message.content)

# Saisie utilisateur
prompt = st.chat_input("Posez votre question...")

if prompt:

    user_message = HumanMessage(content=prompt)

    st.session_state.messages.append(user_message)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("L'agent réfléchit..."):

            result = graph.invoke({
                "messages": st.session_state.messages
            })

            response = result["messages"][-1].content

            st.markdown(response)

    st.session_state.messages.append(
        AIMessage(content=response)
    )