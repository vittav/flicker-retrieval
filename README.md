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

## Example queries

Top 5 results for each query, with CLIP similarity scores.

**"a dog running on the beach"**

![a dog running on the beach](docs/examples/a-dog-running-on-the-beach.png)

**"children playing soccer"**

![children playing soccer](docs/examples/children-playing-soccer.png)

**"a man climbing a rock"**

![a man climbing a rock](docs/examples/a-man-climbing-a-rock.png)

**"a person riding a bike in the snow"**

![a person riding a bike in the snow](docs/examples/a-person-riding-a-bike-in-the-snow.png)

## Q&A example

Top result for "a dog running on the beach", then a question about it:

![Q&A image](docs/examples/qa-image.jpg)

**Q:** What color is the dog and what is it doing?

**A:** The dog appears as a black silhouette. It is running mid-stride across the sandy beach.
## Choices

**Model: CLIP ViT-B/32 (LAION-2B weights), zero-shot.** CLIP is built for exactly this task: one embedding space for images and text. B/32 runs on a laptop CPU (indexing 1,000 images takes a minute or two), and the evaluation (Recall@10 of 92.4%) showed no training or fine-tuning was needed.

**Search: NumPy, no vector database.** 1,000 vectors of 512 numbers fit in memory, and a dot product plus a sort ranks them in milliseconds. Qdrant or Pinecone would add a service without any benefit at this size.

**Data: the official Flickr8k test split** (1,000 images, 5,000 captions). It keeps indexing fast and makes the evaluation comparable to published results.

**Q&A: Gemini free tier instead of Ollama.** The model runs on Google's servers, so the app needs no extra RAM and stays light to deploy. Answers use a low temperature and a short system prompt that keeps them to what is visible in the photo.

**Infra: Docker and docker compose, with a Gradio UI.** The image uses CPU-only PyTorch and has the CLIP weights built in; the dataset and embeddings are mounted from the project folder instead of being copied into the image.

## What didn't work

- **Ollama via Homebrew** failed to install: the formula compiles a dependency (`mlx`) that requires the full Xcode app. Combined with the RAM a local vision model needs, this settled the choice of Gemini.
- **Gemini model availability.** `gemini-2.5-flash` returns 404 for new API keys, and the newest models (`gemini-3.8-flash`, `gemini-3.7-flash`, `gemini-flash-latest`) often failed with 503 or 504 under demand. A comparison of 8 models on the same image and question (`experiments/compare_models.py`) showed `gemini-3.6-flash` and `gemini-3.5-flash` answering correctly in about 3.5 s, so `qa.py` tries those first, with a 10 s timeout per model, the library's silent retries turned off, and a fallback list.
- **Hosting on Hugging Face.** A free Static Space can't run the app, because CLIP and the Gemini call need a Python server, and Gradio Spaces now require a paid plan.
- **Local setup on macOS:** the default `python` was Python 2.7, so the project uses a Python 3.12 virtual environment.
- **Recall@1 understates quality:** Flickr8k has many near-duplicate scenes, and only the caption's original image counts as correct.

Flickr8k is provided for research use.
