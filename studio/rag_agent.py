import re

from pathlib import Path
from functools import lru_cache
from uuid import uuid4

from langchain_core.tools import tool
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage
)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

from langgraph.graph import StateGraph, MessagesState
from langgraph.graph import START, END
from langgraph.prebuilt import ToolNode


# ==================================================
# 1. Dossier PDF
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

PDF_DIR = ROOT_DIR / "pdfs"


# ==================================================
# 2. Modèle Ollama
# ==================================================

llm = ChatOllama(
    model="qwen3:1.7b",
    base_url="http://127.0.0.1:11434",
    temperature=0,
    reasoning=False,
    num_predict=500
)


# ==================================================
# 3. Chargement et indexation des documents
# ==================================================

@lru_cache(maxsize=1)
def charger_documents():

    documents = []

    for pdf in PDF_DIR.glob("*.pdf"):

        print("Chargement :", pdf.name)

        loader = PyPDFLoader(str(pdf))

        documents.extend(loader.load())

    if not documents:

        raise ValueError(
            "Aucun PDF trouvé dans le dossier pdfs."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    return chunks


@lru_cache(maxsize=1)
def creer_retriever():

    chunks = charger_documents()

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://127.0.0.1:11434"
    )

    print("Indexation des documents...")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectorstore.as_retriever(
        search_kwargs={"k": min(10, len(chunks))}
    )


# ==================================================
# 4. Outil de recherche documentaire
# ==================================================

@tool
def rechercher_documentation(question: str) -> str:
    """Recherche les informations pertinentes dans les PDF du cours."""

    question_recherche = question

    recherche_mcp = bool(
        re.search(
            r"\bMCP\b|Model\s+Context\s+Protocol",
            question,
            re.IGNORECASE
        )
    )

    # Enrichissement de la requête
    if recherche_mcp:

        question_recherche += (
            " Model Context Protocol definition "
            "standard protocol AI applications tools "
            "JSON-RPC client server communication"
        )

    print("Requête enrichie :", question_recherche)

    retriever = creer_retriever()

    documents = retriever.invoke(question_recherche)

    # Recherche complémentaire dans tous les passages
    if recherche_mcp:

        passages_definition = [

            doc for doc in charger_documents()

            if re.search(
                r"Model\s+Context\s+Protocol",
                doc.page_content,
                re.IGNORECASE
            )

        ]

        # Ajouter les passages contenant la définition
        documents = passages_definition + documents

    # Supprimer les doublons
    documents_uniques = []

    contenus_vus = set()

    for doc in documents:

        cle = (
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.page_content
        )

        if cle not in contenus_vus:

            contenus_vus.add(cle)

            documents_uniques.append(doc)

    # Conserver les quatre meilleurs passages
    resultats = []

    for doc in documents_uniques[:4]:

        source = Path(
            doc.metadata.get("source", "PDF")
        ).name

        page = doc.metadata.get("page", 0) + 1

        resultats.append(
            f"Source : {source}\n"
            f"Page : {page}\n"
            f"Contenu : {doc.page_content}"
        )

    return "\n\n".join(resultats)


# ==================================================
# 5. Agent de recherche
# ==================================================

llm_tools = llm.bind_tools([
    rechercher_documentation
])


def agent_recherche(state: MessagesState):

    question = next(

        message.content

        for message in reversed(state["messages"])

        if isinstance(message, HumanMessage)

    )

    response = llm_tools.invoke([

        SystemMessage(content=(
            "Tu es un agent de recherche documentaire. "
            "Utilise obligatoirement l'outil "
            "rechercher_documentation pour rechercher "
            "la réponse dans le PDF du cours."
        )),

        HumanMessage(content=question)

    ])

    calls = getattr(response, "tool_calls", [])

    # Mécanisme de secours
    if (
        len(calls) != 1
        or calls[0]["name"] != "rechercher_documentation"
        or not calls[0]["args"].get("question")
        or not calls[0].get("id")
    ):

        print("Activation du mécanisme de secours")

        response = AIMessage(

            content="",

            tool_calls=[{

                "name": "rechercher_documentation",

                "args": {
                    "question": question
                },

                "id": str(uuid4()),

                "type": "tool_call"

            }]

        )

    print("Appel outil :", response.tool_calls)

    return {
        "messages": [response]
    }


# ==================================================
# 6. Agent de génération
# ==================================================

def generer_reponse(state: MessagesState):

    question = next(

        message.content

        for message in reversed(state["messages"])

        if isinstance(message, HumanMessage)

    )

    contexte = state["messages"][-1].content

    response = llm.invoke([

        SystemMessage(content=(

            "Tu es un assistant pédagogique spécialisé "
            "en intelligence artificielle.\n"

            "Réponds précisément à la question posée.\n"

            "Utilise uniquement les passages "
            "documentaires fournis.\n"

            "Ne confonds pas la définition d'une technologie "
            "avec ses exemples d'utilisation.\n"

            "Si le contexte ne contient pas la réponse, "
            "indique-le clairement.\n"

            "Indique le nom du document et la page utilisée.\n"

            "N'invente aucune information ni aucune source.\n"

            "Réponds obligatoirement en français."

        )),

        HumanMessage(content=(

            f"CONTEXTE DOCUMENTAIRE :\n{contexte}\n\n"

            f"QUESTION :\n{question}"

        ))

    ])

    return {
        "messages": [response]
    }


# ==================================================
# 7. Construction du graphe LangGraph
# ==================================================

builder = StateGraph(MessagesState)

builder.add_node(
    "agent_recherche",
    agent_recherche
)

builder.add_node(
    "tools",
    ToolNode([rechercher_documentation])
)

builder.add_node(
    "generer_reponse",
    generer_reponse
)

builder.add_edge(
    START,
    "agent_recherche"
)

builder.add_edge(
    "agent_recherche",
    "tools"
)

builder.add_edge(
    "tools",
    "generer_reponse"
)

builder.add_edge(
    "generer_reponse",
    END
)

graph = builder.compile()


# ==================================================
# 8. Test local
# ==================================================

if __name__ == "__main__":

    result = graph.invoke({

        "messages": [

            HumanMessage(
                content="Selon le cours, qu'est-ce que MCP ?"
            )

        ]

    })

    print("\n=== PASSAGES RECUPERES ===\n")

    for message in result["messages"]:

        if isinstance(message, ToolMessage):

            print(message.content)

    print("\n=== REPONSE FINALE ===\n")

    print(result["messages"][-1].content)