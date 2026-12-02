import json

from pathlib import Path
from datetime import date
from langchain_core.tools import tool


DATA_DIR = Path(__file__).parent / "data"


@tool
def consulter_garantie(numero_serie: str) -> dict:
    """
    Consulte le registre des garanties en lecture seule
    à partir du numéro de série d'un appareil.
    """

    with open(
        DATA_DIR / "garanties.json",
        encoding="utf-8"
    ) as f:
        garanties = json.load(f)

    numero_serie = numero_serie.strip().upper()

    for garantie in garanties:

        if garantie["numero_serie"] == numero_serie:

            expiration = date.fromisoformat(
                garantie["date_expiration"]
            )

            active = (
                date.fromisoformat(garantie["date_achat"])
                <= date.today() <= expiration
            )

            statut = "Active" if active else "Inactive"

            return {
                "numero_serie": numero_serie,
                "appareil": garantie["appareil"],
                "date_achat": garantie["date_achat"],
                "date_expiration": garantie["date_expiration"],
                "statut": statut,
                "sous_garantie": active,
                "source": "Registre local des garanties"
            }

    return {
        "numero_serie": numero_serie,
        "statut": "Introuvable",
        "message": "Aucune garantie trouvée pour ce numéro de série."
    }


# Test de l'outil
if __name__ == "__main__":

    resultat = consulter_garantie.invoke({
        "numero_serie": "PX200-0042"
    })

    print("\n=== VERIFICATION DE GARANTIE ===\n")

    print(json.dumps(
        resultat,
        indent=4,
        ensure_ascii=False
    ))