from mcp.server.fastmcp import FastMCP

# Création du serveur
mcp = FastMCP(
    "MathServer",
    host="127.0.0.1",
    port=8000
)


# Tool 1 : Addition
@mcp.tool()
def addition(a: float, b: float) -> float:
    """Calcule la somme de deux nombres."""
    return a + b


# Tool 2 : Multiplication
@mcp.tool()
def multiplication(a: float, b: float) -> float:
    """Calcule le produit de deux nombres."""
    return a * b


# Démarrage du serveur
if __name__ == "__main__":
    mcp.run(transport="streamable-http")