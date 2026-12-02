from pathlib import Path
from PIL import Image, ImageDraw

IMAGE_DIR = Path(__file__).parent / "data" / "images"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# Image 1 : problème de papier
img = Image.new("RGB", (400, 300), "#202020")
draw = ImageDraw.Draw(img)

draw.rectangle(
    (140, 60, 260, 210),
    outline="orange",
    width=8
)

for y in [100, 130, 160]:
    draw.line(
        (160, y, 240, y),
        fill="orange",
        width=5
    )

draw.ellipse((185, 240, 215, 270), fill="orange")

img.save(IMAGE_DIR / "img_px200_01.png")


# Image 2 : problème de cartouche
img = Image.new("RGB", (400, 300), "#202020")
draw = ImageDraw.Draw(img)

draw.rounded_rectangle(
    (130, 80, 270, 210),
    radius=15,
    outline="red",
    width=8
)

draw.rectangle(
    (160, 55, 240, 80),
    fill="red"
)

draw.ellipse((185, 240, 215, 270), fill="red")

img.save(IMAGE_DIR / "img_px200_02.png")


# Image 3 : bouton alimentation
img = Image.new("RGB", (400, 300), "#202020")
draw = ImageDraw.Draw(img)

draw.arc(
    (120, 70, 280, 230),
    start=310,
    end=590,
    fill="green",
    width=12
)

draw.line(
    (200, 50, 200, 150),
    fill="green",
    width=12
)

img.save(IMAGE_DIR / "img_px200_03.png")

print("Les 3 images ont été créées avec succès.")