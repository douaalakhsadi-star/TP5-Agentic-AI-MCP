import streamlit as st

from studio.rag_agent import graph

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)


# ==================================================
# 1. Configuration
# ==================================================

st.set_page_config(
    page_title="Agentic RAG - TP5",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Agentic RAG - LangGraph")

st.caption(
    "Assistant intelligent pour le cours Agentic AI et MCP"
)


# ==================================================
# 2. Barre latérale
# ==================================================

with st.sidebar:

    st.header("Configuration")

    st.success("LLM : Qwen3:1.7b")

    st.info("Embeddings : nomic-embed-text")

    st.info("Base vectorielle : ChromaDB")

    st.info("Framework : LangGraph")

    st.divider()

    st.header("Document")

    st.write(
        "Support Résumé Agentic AI et MCP - Pr. YOUSSFI"
    )

    st.divider()

    if st.button("Nouvelle conversation"):

        st.session_state.messages = []

        st.rerun()


# ==================================================
# 3. Mémoire
# ==================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ==================================================
# 4. Historique
# ==================================================

for message in st.session_state.messages:

    if isinstance(message, HumanMessage):

        with st.chat_message("user"):

            st.markdown(message.content)

    elif isinstance(message, ToolMessage):

        with st.expander("📄 Passages documentaires récupérés"):

            st.write(message.content)

    elif isinstance(message, AIMessage) and not message.tool_calls:

        with st.chat_message("assistant"):

            st.markdown(message.content)


# ==================================================
# 5. Question utilisateur
# ==================================================

question = st.chat_input(
    "Posez une question sur le cours..."
)

if question:

    user_message = HumanMessage(content=question)

    st.session_state.messages.append(user_message)

    with st.chat_message("user"):

        st.markdown(question)

    try:

        with st.spinner("Recherche dans le PDF du cours..."):

            result = graph.invoke(
                {
                    "messages": st.session_state.messages
                },
                config={"recursion_limit": 15}
            )

        st.session_state.messages = result["messages"]

        st.rerun()

    except Exception as e:

        st.error(f"Erreur : {e}")