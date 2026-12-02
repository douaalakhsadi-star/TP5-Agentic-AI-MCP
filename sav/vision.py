from pathlib import Path
from functools import lru_cache

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


IMAGE_DIR = Path(__file__).parent / "data" / "images"

MODEL_NAME = "openai/clip-vit-base-patch32"


# ==================================================
# 1. Chargement du modèle CLIP
# ==================================================

@lru_cache(maxsize=1)
def charger_clip():

    model = CLIPModel.from_pretrained(MODEL_NAME)

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    model.eval()

    return model, processor


# ==================================================
# 2. Vectorisation d'une image
# ==================================================

def encoder_image(image):

    model, processor = charger_clip()

    inputs = processor(
        images=image.convert("RGB"),
        return_tensors="pt"
    )

    with torch.no_grad():

        features = model.get_image_features(**inputs)

        if hasattr(features, "pooler_output"):
            features = features.pooler_output

        features = torch.nn.functional.normalize(
            features,
            dim=-1
        )

    return features


# ==================================================
# 3. Indexation des images documentaires
# ==================================================

@lru_cache(maxsize=1)
def indexer_images():

    index = []

    for path in sorted(IMAGE_DIR.glob("img_*.png")):

        with Image.open(path) as image:

            vecteur = encoder_image(image)

        index.append({
            "image_ref": path.stem,
            "vecteur": vecteur
        })

    return index


# ==================================================
# 4. Recherche par similarité visuelle
# ==================================================

def rechercher_image(image):

    vecteur_requete = encoder_image(image)

    resultats = []

    for element in indexer_images():

        score = (
            vecteur_requete @ element["vecteur"].T
        ).item()

        resultats.append({
            "image_ref": element["image_ref"],
            "score": round(score, 4)
        })

    resultats.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return resultats


# ==================================================
# 5. Test
# ==================================================

if __name__ == "__main__":

    print("Chargement de CLIP...")

    with Image.open(
        IMAGE_DIR / "img_px200_01.png"
    ) as image:

        # Modification pour simuler une photo différente
        image_test = image.resize((350, 260))

        resultats = rechercher_image(image_test)

    print("\n=== RESULTATS RECHERCHE VISUELLE ===\n")

    for resultat in resultats:

        print(
            resultat["image_ref"],
            "Score :",
            resultat["score"]
        )