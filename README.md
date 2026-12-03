# Flickr8k Image Search

Type a description such as "a dog running on the beach" and get the most similar photos from Flickr8k, ranked. Click a result to ask a question about it.

## How it works

| Part | Model | What it does |
|---|---|---|
| Search | CLIP ViT-B/32 (`laion2b_s34b_b79k`), zero-shot | Embeds images and text into one 512-d space; ranks images by cosine similarity to the query |
| Ask about an image | Gemini (`gemini-3.6-flash`, with fallback models) | Answers a question about the selected photo |

The 1,000 images of the official Flickr8k test split are embedded once (`src/build_index.py`) and saved to `embeddings/`. Each query embeds only the text, so a search takes well under a second.

## Run it

Requirements: Docker, and a free Gemini API key from [Google AI Studio](https://aistudio.google.com).

~~~bash
cp .env.example .env                                     # then put your key in .env
docker compose build
docker compose run --rm app bash scripts/download_data.sh
docker compose run --rm app python src/build_index.py
docker compose up app                                    # open http://localhost:7860
~~~

Search works without a key; only the Ask panel needs it.

## Evaluation

Each of the 5,000 test captions is used as a query, and we check where its own image ranks among the 1,000 test images (`src/evaluate.py`).

| Metric | Result |
|---|---|
| Recall@1 | 62.2% |
| Recall@5 | 86.3% |
| Recall@10 | 92.4% |

Pretrained CLIP finds the exact image in the top 10 for 92% of captions with no training, so no fine-tuning was done. Recall@1 understates quality: Flickr8k has many similar photos, and only the caption's original image counts as correct.

## Project structure

~~~
src/
├── app.py          Gradio app (entry point)
├── search.py       CLIP search
├── qa.py           Gemini Q&A with model fallback
├── build_index.py  embeds the images once
├── evaluate.py     Recall@K evaluation
└── ui/             theme and styles
scripts/            dataset download, Hugging Face deploy
experiments/        model sanity checks and Gemini model comparison
~~~

## Notes

- The free Gemini tier is rate-limited and sometimes overloaded; `qa.py` falls back through several models and shows a friendly message if all are busy.
- Flickr8k is provided for research use.
