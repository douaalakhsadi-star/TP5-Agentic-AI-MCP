import asyncio
import json
import re

from langchain_mcp_adapters.client import MultiServerMCPClient
from garantie import consulter_garantie


# ==================================================
# 1. Agent documentaire
# ==================================================

async def agent_documentaire(state):

    print("\n[Agent documentaire]")

    question = state["question"]
    image_ref = state.get("image_ref", "")

    client = MultiServerMCPClient({
        "sav-documentation": {
            "transport": "streamable_http",
            "url": "http://127.0.0.1:8001/mcp"
        }
    })

    tools = await client.get_tools()

    rag_tool = next(
        tool for tool in tools
        if tool.name == "rag_multimodal"
    )

    print("Appel distant : rag_multimodal")

    resultat = await rag_tool.ainvoke({
        "question": question,
        "image_ref": image_ref
    })

    # Conversion du résultat MCP
    if isinstance(resultat, list):

        for bloc in resultat:

            if isinstance(bloc, dict) and bloc.get("type") == "text":

                resultat = json.loads(bloc["text"])
                break

    elif isinstance(resultat, str):

        resultat = json.loads(resultat)

    return {
        "agent": "agent_documentaire",
        "reponse": resultat["reponse"],
        "sources": resultat.get("sources", []),
        "images": resultat.get("images", [])
    }


# ==================================================
# 2. Agent garantie
# ==================================================

def agent_garantie(state):

    print("\n[Agent garantie]")

    question = state["question"]

    numero_serie = state.get("numero_serie", "")

    # Extraction du numéro de série
    if not numero_serie:

        match = re.search(
            r"PX200-\d+",
            question,
            re.IGNORECASE
        )

        if match:
            numero_serie = match.group().upper()

    if not numero_serie:

        return {
            "agent": "agent_garantie",
            "reponse": "Veuillez fournir votre numéro de série.",
            "sources": [],
            "images": []
        }

    print("Appel local : consulter_garantie")

    resultat = consulter_garantie.invoke({
        "numero_serie": numero_serie
    })

    if resultat["statut"] == "Introuvable":

        reponse = (
            f"Aucune garantie trouvée pour "
            f"le numéro {numero_serie}."
        )

    elif resultat["sous_garantie"]:

        reponse = (
            f"Votre appareil {resultat['appareil']} "
            f"est encore sous garantie jusqu'au "
            f"{resultat['date_expiration']}."
        )

    else:

        reponse = (
            f"La garantie de votre appareil "
            f"{resultat['appareil']} n'est plus active "
            f"à la date actuelle."
        )

    return {
        "agent": "agent_garantie",
        "reponse": reponse,
        "sources": ["Registre local des garanties"],
        "images": []
    }


# ==================================================
# 3. Tests
# ==================================================

async def main():

    print("\n=== TEST AGENT DOCUMENTAIRE ===")

    resultat1 = await agent_documentaire({
        "question": (
            "Mon imprimante PX-200 affiche un voyant "
            "clignotant. Que signifie le pictogramme ?"
        ),
        "image_ref": "img_px200_01"
    })

    print(json.dumps(
        resultat1,
        indent=4,
        ensure_ascii=False
    ))

    print("\n=== TEST AGENT GARANTIE ===")

    resultat2 = agent_garantie({
        "question": (
            "Est-ce que mon imprimante est encore "
            "sous garantie ? Son numéro de série "
            "est PX200-0042."
        )
    })

    print(json.dumps(
        resultat2,
        indent=4,
        ensure_ascii=False
    ))


if __name__ == "__main__":

    asyncio.run(main())