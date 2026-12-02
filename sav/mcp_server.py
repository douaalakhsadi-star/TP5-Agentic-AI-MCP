from mcp.server.fastmcp import FastMCP

from rag_multimodal import rag_multimodal as rag


# Création du serveur MCP
mcp = FastMCP(
    "SAV-Documentation",
    host="127.0.0.1",
    port=8001
)


# Publication de l'outil RAG multimodal
@mcp.tool()
def rag_multimodal(
    question: str,
    image_ref: str = ""
) -> dict:
    """
    Recherche des informations techniques dans les manuels
    des appareils électroniques et leurs figures.

    Retourne une réponse accompagnée de ses sources.
    """

    return rag(
        question=question,
        image_ref=image_ref
    )


# Démarrage du serveur
if __name__ == "__main__":

    print("Démarrage du serveur MCP documentaire...")

    mcp.run(transport="streamable-http")