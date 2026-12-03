import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from PIL import Image, ImageDraw, ImageFont, ImageOps

from qa import ask_about_image
from search import search

IMAGE_DIR = Path("data/Flicker8k_Dataset")
OUT_DIR = Path("docs/examples")
QUERIES = [
    "a dog running on the beach",
    "children playing soccer",
    "a man climbing a rock",
    "a person riding a bike in the snow",
]
QA_QUERY = "a dog running on the beach"
QA_QUESTION = "What color is the dog and what is it doing?"
K = 5
TILE = 240
PAD = 8
LABEL_H = 30


def slug(text: str) -> str:
    return "-".join(text.lower().split())


def load_font():
    try:
        return ImageFont.load_default(size=16)
    except TypeError:
        return ImageFont.load_default()


def save_strip(results, path: Path):
    width = K * TILE + (K + 1) * PAD
    height = TILE + LABEL_H + 2 * PAD
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = load_font()
    for i, (name, score) in enumerate(results):
        img = ImageOps.fit(Image.open(IMAGE_DIR / name).convert("RGB"), (TILE, TILE))
        x = PAD + i * (TILE + PAD)
        canvas.paste(img, (x, PAD))
        draw.text((x + 4, PAD + TILE + 6), f"#{i + 1}  score {score:.3f}", fill=(40, 40, 40), font=font)
    canvas.save(path)


OUT_DIR.mkdir(parents=True, exist_ok=True)
lines = ["## Example queries", "", "Top 5 results for each query, with CLIP similarity scores.", ""]

for query in QUERIES:
    results = search(query, k=K)
    path = OUT_DIR / f"{slug(query)}.png"
    save_strip(results, path)
    lines += [f"**\"{query}\"**", "", f"![{query}]({path.as_posix()})", ""]
    print("saved", path)

top_name, _ = search(QA_QUERY, k=1)[0]
qa_image = OUT_DIR / "qa-image.jpg"
shutil.copy(IMAGE_DIR / top_name, qa_image)
answer = ask_about_image(str(qa_image), QA_QUESTION)

lines += [
    "## Q&A example",
    "",
    f"Top result for \"{QA_QUERY}\", then a question about it:",
    "",
    f"![Q&A image]({qa_image.as_posix()})",
    "",
    f"**Q:** {QA_QUESTION}",
    "",
    f"**A:** {answer}",
    "",
]

(OUT_DIR / "section.md").write_text("\n".join(lines))
print("saved", OUT_DIR / "section.md")
print("A:", answer)
