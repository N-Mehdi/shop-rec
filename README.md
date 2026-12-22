# shop-rec

An Amazon-style product recommender built end to end on
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab), for two shops built
from the **5-core** files of two categories: **Video Games** (25.6k products, 95k customers) and
**Toys and Games** (162k products, 432k customers). Data pipeline with a strict temporal split,
four candidate generators, a LightGBM reranker, a FastAPI service with a Streamlit shop front
(category picker), Prometheus/Grafana monitoring with drift detection, and one-command deployment
with Docker Compose. Heavy training runs on free Kaggle GPUs; every dataset, run, model and
embedding table is tracked in Weights & Biases, named by category.

The demo shop shows, for a chosen category and customer, their purchase history and three blocks:

1. **Recommended for you**: SASRec on the customer's purchase sequence.
2. **Frequently bought together**: item-to-item co-purchases.
3. **Similar products**: text + image (CLIP) embeddings served by Qdrant, which also cover
   brand-new products (cold start).

A fourth list, **Top picks**, is the LightGBM reranking of all candidates.

The shop has two modes. **Go shopping** (the default) lets a visitor search the catalog by title
and fill a basket; the basket lists are recomputed at every addition or removal, treating the
basket as the purchase history of a customer on the shop's "today" (the cutoff). They follow the
moment of purchase: **Recommended next** first, then **Frequently bought together**, then **Top
picks**, all without near duplicates of the basket items (see
[Near-duplicate filter](#near-duplicate-filter-of-the-basket-blocks)). Similar products are no
longer a basket-wide list: every product (search result, recommendation or basket line) has a
**See similar** button that opens its alternatives (`GET /items/{item_id}/similar`) right below
it. **Existing customer** shows a real customer's history and the four blocks, unchanged. Both
modes use the same trained models: the shopping mode adds no training.

## Results

One table per category, test period 2022-01-01 to Sept. 2023, customers with a purchase before
the cutoff (Video Games: all 17,730; Toys and Games: a fixed random sample of 25,000 of 130,498,
see [Evaluation protocol](#evaluation-protocol)). Every model is tuned on a separate validation
window and scored once on test. "Best so far" is the best nDCG@10 of the previous rows.

### Video Games

<!-- SUMMARY:Video_Games:START -->
| Step | Component | Recall@10 | nDCG@10 | Coverage@10 | New-item Recall@10 | Key result |
|---:|---|---:|---:|---:|---:|---|
| 1 | Popularity baseline (last 180 days) | 0.0259 | 0.0141 | 0.0006 | 0.0000 | baseline |
| 2 | Co-occurrence ("Frequently bought together") | 0.0135 | 0.0087 | 0.1878 | 0.0000 | nDCG -38% vs popularity, -38% vs best so far |
| 3 | Similar products (text + CLIP image, Qdrant) | 0.0117 | 0.0074 | 0.6700 | 0.0095 | nDCG -48% vs popularity, -48% vs best so far |
| 4 | SASRec ("Recommended for you") | 0.0324 | 0.0210 | 0.0911 | 0.0000 | nDCG +48% vs popularity, +48% vs best so far |
| 5 | LightGBM reranker over all sources | 0.0422 | 0.0272 | 0.1297 | 0.0083 | nDCG +92% vs popularity, +30% vs best so far |
| 6 | FastAPI + Streamlit serving | – | – | – | – | p95 latency: final 37 ms, similar 87 ms, for-you 14 ms |
| 7 | Prometheus + Grafana, drift, Docker Compose | – | – | – | – | PSI recommended categories 0.11 vs purchases 0.07 |
<!-- SUMMARY:Video_Games:END -->

### Toys and Games

<!-- SUMMARY:Toys_and_Games:START -->
| Step | Component | Recall@10 | nDCG@10 | Coverage@10 | New-item Recall@10 | Key result |
|---:|---|---:|---:|---:|---:|---|
| 1 | Popularity baseline (last 180 days) | 0.0070 | 0.0049 | 0.0001 | 0.0000 | baseline |
| 2 | Co-occurrence ("Frequently bought together") | 0.0043 | 0.0030 | 0.1365 | 0.0000 | nDCG -38% vs popularity, -38% vs best so far |
| 3 | Similar products (text + CLIP image, Qdrant) | 0.0041 | 0.0028 | 0.4820 | 0.0035 | nDCG -44% vs popularity, -44% vs best so far |
| 4 | SASRec ("Recommended for you") | 0.0061 | 0.0043 | 0.1532 | 0.0000 | nDCG -13% vs popularity, -13% vs best so far |
| 5 | LightGBM reranker over all sources | 0.0075 | 0.0050 | 0.1312 | 0.0018 | nDCG +3% vs popularity, +3% vs best so far |
| 6 | FastAPI + Streamlit serving | – | – | – | – | p95 latency: final 37 ms, similar 57 ms, for-you 31 ms |
| 7 | Prometheus + Grafana, drift, Docker Compose | – | – | – | – | PSI recommended categories 0.20 (alert) vs purchases 0.06 |
<!-- SUMMARY:Toys_and_Games:END -->

### Comparing the two categories

The two shops have the same customer behaviour per person (8.1 vs 7.8 ratings before the cutoff,
median 6) but Toys and Games has a 6 times larger catalog, so its training matrix is 6 times
sparser (0.55e-4 vs 3.5e-4) and its sales are spread over a long tail (the 100 recent
best-sellers take 1.9% of test purchases, against 9.3% for Video Games). Every model scores 3 to 5
times lower in absolute terms on Toys and Games, and the ranking of the models changes:

- **SASRec** needs dense sequences. On Video Games it beats popularity by 48% on test, significantly
  and at every horizon. On Toys and Games it beats popularity on validation (+0.0039
  [+0.0032, +0.0047]) and over the first 90 and 180 days of the test period (+31% and +16%), but
  its advantage fades with the horizon and it ends 13% below over the full 20 months (paired
  bootstrap −0.0006 [−0.0014, +0.0002], not significant). With a 142k-product softmax and few
  repeats of each transition, it learns short-term continuations that age quickly, while the
  Christmas best-sellers counted by popularity keep selling all year.
- **The reranker** is bounded by its candidates. On Video Games 16.0% of test purchases are in the
  ~170 candidates per customer, and the reranker adds 30% over SASRec (+0.0062 [+0.0048,
  +0.0077]). On Toys and Games only 4.5% are, the reranker learns from 2,939 positives, and it only
  ties popularity (+0.0001 [−0.0006, +0.0009]); the ablation even improves when co-occurrence or
  content features are removed, a sign of overfitting that the protocol does not allow to fix on
  the test set.
- **Seasonality** matters for Toys and Games only: its validation window (July–December 2021)
  contains Christmas and favours personalised models, its test period starts right after it. The
  same model ranking flips between validation and test for co-occurrence, similar products and
  SASRec.

Main findings:

- Recent popularity is a strong baseline in both categories; all-time popularity is 3 to 4 times
  weaker.
- On Video Games, each step is measured against the previous one and the final reranker reaches
  nDCG@10 0.0272, **+92% over popularity and +30% over SASRec**, both significant.
- On Toys and Games, no model significantly beats recent popularity over the full test period; the
  personalised models win on validation and on the first months after the cutoff, which points to
  a retraining cadence (the drift report raises an alert after 6 months) rather than to a better
  single model.
- Content similarity (text + CLIP image) is the only single source that reaches new products and
  covers 48–67% of the catalog, but it is a weak ranker in both shops.

## Data

Both shops use the 5-core ratings (`benchmark/5core/rating_only/<category>.csv`: every user and
every product has at least 5 ratings over the whole period; a rating is a purchase proxy) and the
product metadata (`raw/meta_categories/meta_<category>.jsonl`, restricted to the 5-core products:
titles, descriptions, images, prices, category paths).

| | Video Games | Toys and Games |
|---|---:|---:|
| Ratings (first per user and product) | 814,586 | 3,861,886 |
| Customers | 94,762 | 432,264 |
| Products (catalog) | 25,612 | 162,035 |
| Ratings per customer before the cutoff (mean / median) | 8.1 / 6 | 7.8 / 6 |
| Density of the training matrix | 3.5e-4 | 0.55e-4 |
| Test customers with a history | 17,730 | 130,498 |
| Products first sold after the cutoff ("new") | 2,136 | 20,106 |
| Test purchases on new products | 42% | 44% |
| Test purchases on the 100 best-sellers of the last 180 days before the cutoff | 9.3% | 1.9% |
| Products with a price / an image | 67% / 100% | 64% / 100% |

**Cutoff.** `SPLIT_CUTOFF_DATE` stays at 2022-01-01 for both categories. The rule was to move it
for a category only if it left too few test customers with a history; it does not:

| Candidate cutoff | Video Games: test customers with history | Toys and Games |
|---|---:|---:|
| 2021-01-01 | 26,111 | 185,047 |
| 2021-07-01 | 21,847 | 159,097 |
| **2022-01-01 (kept)** | **17,730** | **130,498** |
| 2022-07-01 | 12,593 | 94,247 |
| 2023-01-01 | 6,656 | 50,182 |

2022-01-01 gives 3.5 to 25 times more scored customers than any earlier version of this project,
keeps a 20-month test period and a 180-day validation window identical in both categories (so the
two shops are directly comparable), and a later date would only shorten the test period. The size
of Toys and Games is a compute problem, not a protocol one: it is solved by sampling the scored
customers (below), not by moving the cutoff.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline, per category (local CPU + Kaggle GPU)"]
        HF[(Hugging Face<br/>5-core ratings + metadata)] --> PREP[prepare_data<br/>Parquet + temporal split]
        PREP --> POP[Popularity]
        PREP --> COOC[Co-occurrence]
        PREP --> EMB["Embeddings kernel<br/>MiniLM + CLIP ViT-B/32 (GPU)"]
        PREP --> SAS["SASRec kernel<br/>(GPU, content-initialised)"]
        EMB --> SIM[Similar products]
        EMB --> SAS
        POP & COOC & SIM & SAS --> CAND[Candidates + point-in-time features]
        CAND --> LGBM[LightGBM LambdaRank]
        PREP & EMB & SAS & LGBM --> WB[(W&B runs + Artifacts<br/>dataset-/embeddings-/sasrec-/reranker-&lt;category&gt;)]
    end
    subgraph Stack["docker compose (AMAZON_CATEGORIES)"]
        BOOT[bootstrap<br/>data + artifacts + index per category] --> QD[(Qdrant<br/>products_&lt;category&gt;)]
        BOOT --> API[FastAPI<br/>?category=...]
        QD --> API
        API --> UI[Streamlit shop<br/>category picker]
        API -- /metrics --> PROM[Prometheus] --> GRAF[Grafana]
    end
    WB --> BOOT
```

## Quick start

```bash
cp .env.example .env          # then fill WANDB_API_KEY and GRAFANA_ADMIN_PASSWORD (HF_TOKEN optional)
docker compose up --build     # first start: about 3.5 min of bootstrap for both categories
```

| Service | URL |
|---|---|
| Shop (Streamlit) | http://localhost:8501 |
| API docs (FastAPI) | http://localhost:8000/docs |
| Grafana (admin / `GRAFANA_ADMIN_PASSWORD`) | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| Qdrant | http://localhost:6333/dashboard |

`AMAZON_CATEGORY` is the default category (scripts without `--category`, API default);
`AMAZON_CATEGORIES` lists the categories, comma-separated, that the bootstrap prepares and the
API serves (default: `Video_Games,Toys_and_Games`). Host ports come from `.env` (`API_PORT`,
`PROMETHEUS_PORT`, `GRAFANA_PORT`, plus optional `UI_PORT` and `QDRANT_HOST_PORT`). The bootstrap
downloads the prepared tables and the models of each category from the W&B project of the
`WANDB_API_KEY` account (`WANDB_ENTITY` overrides the entity); without a dataset artifact it
rebuilds the tables from Hugging Face (3.3 GB of raw files for the two categories).

### API

Every endpoint takes `?category=` (one of `AMAZON_CATEGORIES`, default `AMAZON_CATEGORY`; 404
otherwise), and the recommendation endpoints take `?k=` (default `TOP_K`).

| Endpoint | Description |
|---|---|
| `GET /categories` | Served shops with display name, catalog size, customers, cutoff and basket limit |
| `GET /items/search?q=&limit=` | Title search, case-insensitive: every word must start a word of the title; the query as a phrase first, then recent popularity. Without `q`: popular products |
| `POST /recommendations/session` | Shopping mode: body `{"category", "items": [ordered item ids], "k"}`, returns the three basket blocks in display order: `for-you`, `bought-together`, `final` (see below) |
| `GET /recommendations/{user_id}/for-you` | Block 1, SASRec (popularity for unknown users) |
| `GET /recommendations/{user_id}/bought-together` | Block 2, co-purchases of the recent items |
| `GET /recommendations/{user_id}/similar` | Block 3, similar products with new products promoted |
| `GET /recommendations/{user_id}` (or `/final`) | Final reranked list |
| `GET /items/{item_id}/similar`, `/items/{item_id}/bought-together` | Product-page blocks |
| `GET /users`, `/users/{user_id}/history`, `/items/{item_id}` | Demo helpers |
| `GET /health`, `GET /metrics` | Readiness and Prometheus metrics |

`POST /recommendations/session` treats the basket as the history of a customer dated the cutoff
and runs it through the same service code as a real customer: the same sources, the same
candidate builder and the same reranker features (`user_history_len` = basket size,
`user_last_purchase_days` = 0, `same_store_share` over the basket, ...). Basket items are never
recommended; an empty basket gets the popular products; duplicates are collapsed; unknown ids
return 404 with the list of unknown ids; more than `[serving] max_basket_items` products (50, the
SASRec context length) returns 422. The blocks come back in display order and without near
duplicates of the basket items (next section); alternatives of one product come from
`GET /items/{item_id}/similar`.

```bash
# Mario Kart 8 Deluxe + Switch Pro Controller in the basket
curl -s -X POST localhost:8000/recommendations/session -H 'content-type: application/json' \
  -d '{"category": "Video_Games", "items": ["B071XNBL33", "B0714J4D8X"], "k": 5}'
```

### Near-duplicate filter of the basket blocks

A basket block should not offer the same product again under another listing (another edition,
bundle or colour of a basket item). In the shopping mode, a recommended product is dropped when it
has the **same product category** as a basket item (`models/<category>/categories.parquet`; the
"Other" catch-all never matches) and their fused text + image cosine (the vectors of the similar
products, step 3) is at least `near_duplicate_threshold`. Each block ranks `overfetch` × k
(30 for k = 10) candidates, drops basket items and near duplicates, and tops up from recent popularity if fewer
than k remain. The filter only applies to basket blocks: the customer mode and the
product-page endpoints are unchanged. Settings are the `[shopping]` table of
`configs/params.toml`; a threshold above 1 disables the filter.

**Choosing the threshold on validation, never on test** (`scripts/evaluate_near_duplicates.py
--category C`). Real customer histories stand in for baskets: each validation customer (purchase
before the validation cutoff, 180 days before the test cutoff) gets the `for-you` and
`bought-together` blocks with the models of the validation phase (SASRec trained before that
cutoff), with and without the filter, scored against their purchases in the validation window.
`final` is left out of the choice because the reranker is trained on that window's labels. The
selected value is the **lowest** threshold of the grid whose mean relative nDCG@10 loss over the
two blocks stays within 2% (`max_relative_ndcg_loss`): the strictest filter that the metrics
tolerate, because the metrics cannot reward the diversity the filter buys. Validation nDCG@10 /
Recall@10 and products replaced per list (10 slots):

| Threshold | Video Games `for-you` | `bought-together` | Replaced | Toys and Games `for-you` | `bought-together` | Replaced |
|---|---|---|---:|---|---|---:|
| off | 0.0230 / 0.0378 | 0.0111 / 0.0187 | 0 | 0.0065 / 0.0101 | 0.0045 / 0.0070 | 0 |
| 0.70 | 0.0220 / 0.0370 | 0.0110 / 0.0183 | 0.42 | 0.0055 / 0.0087 | 0.0034 / 0.0054 | 0.99 |
| 0.75 | **0.0225 / 0.0376** | **0.0111 / 0.0185** | 0.22 | 0.0058 / 0.0090 | 0.0037 / 0.0058 | 0.58 |
| 0.80 | 0.0227 / 0.0374 | 0.0112 / 0.0187 | 0.09 | 0.0061 / 0.0096 | 0.0041 / 0.0065 | 0.28 |
| 0.85 | 0.0229 / 0.0377 | 0.0112 / 0.0187 | 0.03 | 0.0063 / 0.0098 | 0.0043 / 0.0068 | 0.11 |
| 0.90 | 0.0230 / 0.0378 | 0.0111 / 0.0187 | 0.01 | **0.0064 / 0.0100** | **0.0044 / 0.0070** | 0.03 |
| 0.95 | 0.0230 / 0.0378 | 0.0111 / 0.0187 | 0.00 | 0.0065 / 0.0101 | 0.0045 / 0.0070 | 0.00 |

Validation users: 9,039 (Video Games), the seeded sample of 25,000 (Toys and Games). "Replaced" is
the mean over the two blocks. Selected: **0.75 for Video Games** (mean nDCG loss 1.3%) and
**0.90 for Toys and Games** (1.0%; 0.85 already loses 3.1%). Toys have one-level categories
("Preschool", "Puzzles", ...), so the same category holds more distinct products that look alike
(two puzzles, two plush toys), and a low threshold removes products that customers do buy
together; Video Games categories have two levels (platform and product type), so a same-category
match at 0.75 is a closer substitute. The values are written in `[shopping]` and
`[overrides.Toys_and_Games.shopping]`.

**Effect on test** (test customers, selected threshold, all three blocks, scored once):

| Block | Video Games nDCG@10 off → on | Recall@10 off → on | Replaced | Toys and Games nDCG@10 off → on | Recall@10 off → on | Replaced |
|---|---|---|---:|---|---|---:|
| Recommended next (`for-you`) | 0.0210 → 0.0201 (-3.8%) | 0.0324 → 0.0313 (-3.4%) | 0.20 | 0.0043 → 0.0043 (-0.0%) | 0.0061 → 0.0061 (0.0%) | 0.02 |
| Frequently bought together | 0.0087 → 0.0084 (-3.5%) | 0.0135 → 0.0129 (-3.9%) | 0.22 | 0.0030 → 0.0030 (-0.0%) | 0.0043 → 0.0043 (-0.6%) | 0.05 |
| Top picks (`final`) | 0.0272 → 0.0264 (-2.8%) | 0.0422 → 0.0407 (-3.5%) | 0.52 | 0.0050 → 0.0050 (-1.1%) | 0.0075 → 0.0074 (-1.0%) | 0.06 |

Users: 17,730 (Video Games), 25,000 (Toys and Games sample). **The filter lowers every score**,
by about 3–4% on Video Games and at most 1% on Toys and Games. This is expected and is the price
of the feature: a customer who bought one edition of a product does sometimes buy another, and
those repeat-like purchases count as hits. The Video Games loss on test is larger than on
validation (3.8% vs 2.3% on `for-you`, 3.5% vs 0.3% on `bought-together`), and the 2% tolerance
was not met on test (mean loss 3.7%): small in absolute terms (0.0008 nDCG for a fifth of a
product replaced per list) but negative on all three blocks. The benefit (no second copy of
the same game in a basket of a visitor) is not measurable with purchase data and is the reason
the filter is on. `final` replaces more products (0.52 per list on Video Games), likely because
its candidates include the content-similar products of step 3.

## Reproducing the pipeline

Every script takes `--category` (default `AMAZON_CATEGORY`); artefacts are named by category:
`data/processed/<category>/`, `models/<category>/`, `results/<category>/`, Qdrant collection
`<QDRANT_COLLECTION>_<category>`, W&B artifacts `<kind>-<category>`, Kaggle kernels
`<KAGGLE_USERNAME>/shop-rec-<job>-<category>`. Per-category hyperparameters are the
`[overrides.<category>]` tables of `configs/params.toml`.

```bash
uv sync --all-extras                               # Python 3.12, CPU-only torch locally
uv run ruff check . && uv run pytest               # lint + 100 tests (also run in GitHub Actions)

C=Toys_and_Games                                   # or Video_Games
uv run python scripts/download_data.py --category $C --dry-run   # announces the size (2.9 GB for Toys)
uv run python scripts/download_data.py --category $C
uv run python scripts/prepare_data.py --category $C   # Parquet tables, split statistics, W&B dataset
uv run python scripts/run_step1_popularity.py --category $C
uv run python scripts/run_step2_cooccurrence.py --category $C

# GPU jobs: test locally on a sample, then build and push the self-contained Kaggle kernel
uv run python scripts/compute_embeddings.py --category $C --sample
uv run python scripts/build_kaggle_kernel.py embeddings --category $C   # owner: KAGGLE_USERNAME
kaggle kernels push -p kaggle/embeddings/build/$C
uv run python scripts/fetch_kaggle_output.py embeddings --category $C   # + W&B artifact
uv run python scripts/build_qdrant_index.py --category $C   # needs Qdrant (docker compose up -d qdrant)
uv run python scripts/run_step3_similar.py --category $C
uv run python scripts/build_kaggle_kernel.py sasrec --category $C       # same push/fetch cycle
uv run python scripts/run_step4_sasrec.py --category $C
uv run python scripts/run_step5_reranker.py --category $C
uv run python scripts/build_categories.py --category $C
uv run python scripts/drift_report.py --category $C
uv run python scripts/benchmark_api.py --category $C      # against a running API
uv run python scripts/analyze_horizon.py --category $C    # optional analyses
uv run python scripts/compare_models.py --category $C
uv run python scripts/update_readme.py                    # refresh the tables of every category
```

Kaggle kernels embed the `shoprec` wheel, `configs/params.toml` and their category, so they need
no dataset upload; they run on CPU with `--sample` exactly as shipped. The SASRec kernel mounts
the output of the embeddings kernel of the same category. Runs pushed through the Kaggle API
cannot read notebook secrets, so the kernels save their outputs and `fetch_kaggle_output.py`
versions them in W&B Artifacts from the local machine (it checks that the manifest belongs to the
requested category).

Hyperparameters live in `configs/params.toml`; paths, URLs and secrets in `.env`; the
configuration selected on validation for each model is stored next to its metrics in
`results/<category>/metrics.json`, which the reranker, the API and the bootstrap read.

## Evaluation protocol

- **Data**: 5-core ratings of the category, first event per (user, product).
- **Strict temporal split** at `SPLIT_CUTOFF_DATE` (2022-01-01): models only see interactions
  before it; the test period runs from the cutoff to the end of the data (Sept. 2023).
- **Scored users**: test users with at least one interaction before the cutoff. Their history is
  frozen at the cutoff; their targets are the distinct products they bought afterwards. Toys and
  Games has 130,498 of them; every model of that category is scored on the same fixed random
  sample of 25,000 (`eval.max_users`, seed 42), and the same cap applies to the validation and
  reranker-training windows. This keeps the CPU steps tractable (one similar-products grid takes
  18 min on 25,000 users) while leaving the bootstrap intervals narrow enough to separate the models.
- **Metrics**: Recall@10, nDCG@10 (binary relevance), catalog coverage@10 (share of the catalog
  that appears in at least one list), and the same Recall/nDCG restricted to **new products**
  (bought in the test period, never sold before the cutoff) and to **warm products**.
- **Hyperparameters** are tuned on a validation split (fit before cutoff − 180 days, score on the
  180 days before the cutoff), never on the test period. The selected configuration is scored
  once on test.

## Detailed results

Every evaluated variant, same split. "Warm" targets are products sold before the cutoff; "new"
targets were never sold before it.

### Video Games

<!-- RESULTS:Video_Games:START -->
| Step | Model | Recall@10 | nDCG@10 | Coverage@10 | Warm-item nDCG@10 | New-item Recall@10 | New-item nDCG@10 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Popularity (all-time) | 0.0054 | 0.0033 | 0.0007 | 0.0045 | 0.0000 | 0.0000 |
| 1 | Popularity (last 180 days) | 0.0259 | 0.0141 | 0.0006 | 0.0193 | 0.0000 | 0.0000 |
| 2 | Co-occurrence (count, 365d, min_count=3) + popularity fill | 0.0135 | 0.0087 | 0.1878 | 0.0119 | 0.0000 | 0.0000 |
| 3 | Similar products (CLIP image only) | 0.0078 | 0.0050 | 0.6531 | 0.0050 | 0.0065 | 0.0036 |
| 3 | Similar products (text only) | 0.0112 | 0.0074 | 0.7051 | 0.0071 | 0.0101 | 0.0057 |
| 3 | Similar products (text+image) + new-item accent | 0.0130 | 0.0081 | 0.6461 | 0.0061 | 0.0174 | 0.0102 |
| 3 | Similar products (text+image, w=0.5) | 0.0117 | 0.0074 | 0.6700 | 0.0073 | 0.0095 | 0.0055 |
| 4 | SASRec (730-day window, content-initialised) | 0.0324 | 0.0210 | 0.0911 | 0.0286 | 0.0000 | 0.0000 |
| 5 | LightGBM reranker (all sources) | 0.0422 | 0.0272 | 0.1297 | 0.0348 | 0.0083 | 0.0048 |
<!-- RESULTS:Video_Games:END -->

### Toys and Games

<!-- RESULTS:Toys_and_Games:START -->
| Step | Model | Recall@10 | nDCG@10 | Coverage@10 | Warm-item nDCG@10 | New-item Recall@10 | New-item nDCG@10 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Popularity (all-time) | 0.0020 | 0.0013 | 0.0001 | 0.0015 | 0.0000 | 0.0000 |
| 1 | Popularity (last 180 days) | 0.0070 | 0.0049 | 0.0001 | 0.0059 | 0.0000 | 0.0000 |
| 2 | Co-occurrence (count, 365d, min_count=3) + popularity fill | 0.0043 | 0.0030 | 0.1365 | 0.0036 | 0.0000 | 0.0000 |
| 3 | Similar products (CLIP image only) | 0.0026 | 0.0020 | 0.4878 | 0.0022 | 0.0016 | 0.0010 |
| 3 | Similar products (text only) | 0.0043 | 0.0029 | 0.4822 | 0.0028 | 0.0042 | 0.0024 |
| 3 | Similar products (text+image) + new-item accent | 0.0041 | 0.0028 | 0.4775 | 0.0026 | 0.0050 | 0.0029 |
| 3 | Similar products (text+image, w=0.5) | 0.0041 | 0.0028 | 0.4820 | 0.0028 | 0.0035 | 0.0019 |
| 4 | SASRec (all history, content-initialised) | 0.0061 | 0.0043 | 0.1532 | 0.0053 | 0.0000 | 0.0000 |
| 5 | LightGBM reranker (all sources) | 0.0075 | 0.0050 | 0.1312 | 0.0060 | 0.0018 | 0.0009 |
<!-- RESULTS:Toys_and_Games:END -->

## Step notes

### Step 1 – Recent popularity is a strong baseline, much stronger on Video Games

Popularity over the last 180 days reaches nDCG@10 0.0141 on Video Games and 0.0049 on Toys and
Games; all-time popularity is 3 to 4 times weaker in both. Video Games purchases follow releases:
9.3% of test purchases go to the 100 best-sellers of the last 180 days before the cutoff, against
1.9% for Toys and Games, whose sales are spread over a long tail.

### Step 2 – Co-occurrence loses to popularity on both test periods (real, explained)

The grid (normalisation × window × recency decay × minimum pair count, 36 configurations) selects
raw counts over a 365-day window, recency decay 0.5 and `min_count = 3` in both categories.

- **Video Games**: co-occurrence is below popularity on validation too (0.0111 vs 0.0135), and at
  every test horizon (table below), so it is not a horizon effect: the paired bootstrap gives
  −0.0054 [−0.0066, −0.0042] on test. Co-purchases link a customer to accessories and older games
  of the same platform, while the next purchases are mostly new releases.
- **Toys and Games**: co-occurrence beats popularity on validation (0.0045 vs 0.0026) and loses
  on test (0.0030 vs 0.0049). This is seasonality: the validation popularity is counted on
  January–June 2021 and scored on July–December 2021 (Christmas), whereas the test popularity is
  counted on the Christmas season itself, whose best-sellers stay popular afterwards. Both
  differences are significant: +0.0019 [+0.0013, +0.0026] on validation, −0.0019
  [−0.0026, −0.0012] on test.

| Test horizon (Video Games) | Users | Popularity | Co-occurrence | Similar | SASRec |
|---|---:|---:|---:|---:|---:|
| 90 days | 5,592 | 0.0197 | 0.0112 | 0.0089 | 0.0278 |
| 180 days | 9,035 | 0.0175 | 0.0102 | 0.0082 | 0.0252 |
| 365 days | 15,183 | 0.0147 | 0.0088 | 0.0077 | 0.0219 |
| full (20 months) | 17,730 | 0.0141 | 0.0087 | 0.0074 | 0.0210 |

| Test horizon (Toys and Games, sample) | Users | Popularity | Co-occurrence | Similar | SASRec |
|---|---:|---:|---:|---:|---:|
| 90 days | 8,716 | 0.0048 | 0.0040 | 0.0044 | 0.0063 |
| 180 days | 13,516 | 0.0045 | 0.0035 | 0.0038 | 0.0052 |
| 365 days | 21,938 | 0.0049 | 0.0031 | 0.0030 | 0.0044 |
| full (20 months) | 25,000 | 0.0049 | 0.0030 | 0.0028 | 0.0043 |

Lists are computed once at the cutoff; only the targets change with the horizon
(`scripts/analyze_horizon.py`). On Toys and Games the personalised models decay with the horizon
while popularity stays flat.

### Step 3 – Content similarity covers the catalog and new products, but is a weak ranker here

Text (MiniLM) and image (CLIP ViT-B/32) embeddings of every product were computed on a Kaggle GPU
(Video Games: 25,612 products in 6 min; Toys and Games: 162,035 products and 162,015 images in
39 min) and versioned as W&B artifacts. The fused vector (text weight 0.5, chosen on validation in
both categories) is served by Qdrant; HNSW search agrees with exact search on 99.8% (Video Games)
and 99.7% (Toys and Games) of the top-10 neighbours.

- Similar products cover 67% (Video Games) and 48% (Toys and Games) of the catalog, against
  0.06% and 0.01% for popularity, and they are the only single model that reaches new products,
  which make up 42–44% of the test purchases.
- They are nevertheless below popularity on test (Video Games 0.0074 vs 0.0141, bootstrap
  −0.0068 [−0.0081, −0.0054]; Toys and Games 0.0028 vs 0.0049): in these dense 5-core categories
  "what sells now" predicts better than "what looks like my last purchases". On Toys and Games
  they beat popularity on validation (0.0040 vs 0.0026), the same seasonal reversal as step 2.
- Text + image ≥ text only > image only in both categories.
- **Catalog bias**: the metadata only lists products that are eventually rated, so a new-item
  boost partly exploits knowledge of the future. The new-item accent (selected on validation:
  Video Games boost 0.05 with 10 extra new neighbours per query, Toys and Games boost 0.02) raises
  new-item Recall@10 (0.0095 → 0.0174 and 0.0035 → 0.0050) but lowers warm-item nDCG; later steps
  use the variant without the accent, as before.

### Step 4 – SASRec wins on Video Games, only on short horizons on Toys and Games

SASRec (2 blocks, 64 dims, full-catalog cross-entropy) is trained on a Kaggle GPU in two phases:
a grid with early stopping on the validation window (training window × content initialisation
from a PCA of the text embeddings), then a refit before the cutoff for the best number of
epochs. Checkpoints and curves are versioned as W&B artifacts (`sasrec-<category>`).

- **Video Games**: best variant = customers active in the last 730 days, content-initialised,
  16 epochs (31,549 sequences, 23,476 products; the 8-variant grid took 18 min). Test nDCG@10
  0.0210, **+48% over popularity**, significant on both periods (paired bootstrap +0.0068
  [+0.0054, +0.0083] on test, +0.0095 [+0.0073, +0.0118] on validation) and ahead at every
  horizon. Content initialisation helps in every training window (validation nDCG +0.0004 to
  +0.0026).
- **Toys and Games**: batch size 128 and a 4-variant grid (all history or last 730 days ×
  content initialisation), because one epoch over 394,041 sequences and a 141,929-product softmax
  takes 2.5 min on the Kaggle GPU (the whole kernel took 3 h 04). Best variant = all history,
  content-initialised, 16 epochs (validation nDCG@10 0.0065, against 0.0059 to 0.0063 for the
  other variants and 0.0026 for popularity). Test nDCG@10 0.0043, 13% below popularity over the full
  period (bootstrap −0.0006 [−0.0014, +0.0002], not significant) but 31% above it over the first
  90 days (table of step 2). It reaches more customers than popularity (414 vs 377 with at least
  one hit) and 15% of the catalog, but ranks the hits lower.

### Step 5 – The reranker is the best model on Video Games and ties popularity on Toys and Games

Candidates: top-50 of each source (recent popularity, co-occurrence, similar products, SASRec),
~170 per user. Features are computed at the cutoff only: popularity (180 days and all time), item
age and days since last sale, user recency and history length, co-occurrence score/rank, max
text/image/fused similarity to the last purchases, SASRec score/rank, share of the history from
the same store, number of sources. LightGBM LambdaRank is trained on the 180 days **before** the
cutoff (sources refitted before 2021-07-05, SASRec phase-1 checkpoint), early-stopped on held-out
users, then applied to candidates generated at the cutoff.

| | Video Games | Toys and Games |
|---|---:|---:|
| Training positives (window before the cutoff) | 2,719 | 2,939 |
| Candidate recall on test (ceiling of any reranker) | 16.0% | 4.5% |
| nDCG@10 vs best single model | +30% vs SASRec | +3% vs popularity |
| Paired bootstrap of the difference | +0.0062 [+0.0048, +0.0077] | +0.0001 [−0.0006, +0.0009] |
| Warm-item nDCG@10 (reranker vs best single) | 0.0348 vs 0.0286 | 0.0060 vs 0.0059 |
| Catalog coverage@10 | 13.0% | 13.1% |

Feature-group ablation (retrained without the group, same candidates), test nDCG@10:

| Variant | Video Games | Toys and Games |
|---|---:|---:|
| All features | 0.0272 | 0.0050 |
| No SASRec features | 0.0251 | 0.0050 |
| No co-occurrence features | 0.0268 | 0.0055 |
| No content-similarity features | 0.0236 | 0.0055 |
| No popularity/recency features | 0.0228 | 0.0046 |

- **Video Games**: every feature group helps; popularity/recency and content similarity matter
  most (−0.0044 and −0.0036 when removed), and the reranker beats SASRec on warm products (0.0348
  vs 0.0286) while recovering some new products (new-item Recall@10 0.0083) that SASRec cannot
  recommend. Top features by gain: SASRec score and rank, item age.
- **Toys and Games**: the 25,000 sampled customers yield 2,939 positives among 4.2 million
  candidate rows, and only 4.5% of the test purchases are in the candidates. The model leans on
  popularity (top feature by gain: popularity rank, then SASRec score, co-occurrence rank, days
  since last sale) and ties recent popularity. Removing co-occurrence or content features raises
  test nDCG@10 to 0.0055: the model overfits these features on the pre-cutoff window. This is
  reported, not fixed: choosing the feature set on these test ablations would leak the test set.
  The hyperparameters of the reranker are shared by both categories (`[reranker]` in
  `configs/params.toml`); the whole step takes 34 min and 11 GB of RAM on Toys and Games.

### Step 6 – Serving: one API for both shops

The API loads every category of `AMAZON_CATEGORIES` once at startup (state frozen at the cutoff,
"today" for the demo shop); similar-product neighbours come from the category's Qdrant collection
(point id = embedding row, LRU-cached). Client-side latency over 300 distinct customers of each
shop after a 20-customer warm-up, on a freshly started API (`scripts/benchmark_api.py`, 12-core
laptop CPU, k = 10):

| Endpoint | Video Games p50 | p95 | Toys and Games p50 | p95 |
|---|---:|---:|---:|---:|
| `for-you` (SASRec) | 7.3 ms | 13.6 ms | 14.5 ms | 31.4 ms |
| `bought-together` | 2.4 ms | 3.0 ms | 2.4 ms | 5.0 ms |
| `similar` (Qdrant, new-item accent) | 56.9 ms | 86.7 ms | 35.6 ms | 57.1 ms |
| `final` (candidates + features + LightGBM) | 30.4 ms | 36.5 ms | 33.5 ms | 37.3 ms |

The `similar` block pays up to 10 Qdrant queries for a customer seen for the first time; `final`
runs after it in the benchmark and reuses part of those neighbours. A first benchmark run, done
while the drift report was using every core and with the neighbour cache warm from a previous
pass, gave misleading numbers (p95 from 4 ms to 122 ms); the table above is the clean rerun.

**Shopping mode** (`POST /recommendations/session`, the three basket blocks in one call, with the
near-duplicate filter at the selected thresholds). Each basket is the last 1, 3 or 10 purchases
of a distinct customer, 300 baskets per size after a 20-call warm-up, each size on its own freshly
started API (`benchmark_api.py --target session --basket-sizes N`, results in
`results/<category>/session_latency.json`):

| Basket | Video Games p50 | p95 | Toys and Games p50 | p95 |
|---|---:|---:|---:|---:|
| 1 product | 25.7 ms | 31.8 ms | 43.1 ms | 52.7 ms |
| 3 products | 34.7 ms | 49.0 ms | 43.1 ms | 62.5 ms |
| 10 products | 30.7 ms | 36.5 ms | 38.8 ms | 44.8 ms |

Compared with the earlier four-block session (p95 58–104 ms), dropping the basket-wide
similar-products block lowers the p95 by 24–56%: the remaining cost is `final`, whose candidates include the Qdrant neighbours of the
last `similar.history_items` = 5 products, and SASRec, whose input is always padded to 50 items,
so beyond 5 products the latency stops growing. The cost of ranking 30 instead of 10 candidates per
block and of the filter (one matrix product per basket category) is included but was not
isolated. 3-product baskets keep
a heavier tail than 10-product ones, as in the four-block measurement; this is not explained by
the work done. Product search (`/items/search`) takes 4–20 ms on the 162k Toys and Games titles;
"See similar" calls `GET /items/{item_id}/similar` (one Qdrant query).

**No offline evaluation of the shopping mode.** It reuses models trained and evaluated on real
customer histories; every metric published in this README is measured on those histories,
including the effect of the near-duplicate filter, measured with customer histories standing in
for baskets. A
basket typed by a visitor is not a purchase sequence (no dates, products added in any order,
possibly from several needs at once), so the reported nDCG and recall say nothing about how good
the basket recommendations are. Measuring that would need logged sessions with their next
purchases, which this dataset does not have.

### Step 7 – Monitoring and packaging

- The API exports Prometheus metrics: request count, latency histogram and 5xx errors per route
  template, and per **shop** (category): recommended items per block (basket sessions as
  `session-<block>`) and product category, share
  of new products, score histogram per block, and the PSI of the latest drift report. Grafana
  provisions its datasource and an 8-panel dashboard with a `shop` selector
  (`docker/grafana`, generated by `scripts/build_grafana_dashboard.py`).
- **Product categories** come from the metadata category paths, which cover 97% of the products
  of both shops: two levels for Video Games ("PC / Games", "Legacy Systems / Nintendo Systems",
  ...) and one level for Toys and Games ("Preschool", "Games & Accessories", ...; two levels would
  leave 34% in "Other"), 20 most frequent kept. The k-means clustering of text embeddings is kept
  as a fallback for categories whose metadata is too sparse.
- **Drift detection** (`scripts/drift_report.py`): the trained models are frozen and the features
  are refreshed, as in production. Serving at the cutoff (reference) is compared with serving 180
  days later (current); neither period was used for training. PSI > 0.2 raises an alert.

| Dimension | Video Games PSI | Toys and Games PSI |
|---|---:|---:|
| Categories of recommended products | 0.11 (JS 0.14) | **0.20 (JS 0.19), alert** |
| Reranker scores of the top-10 | 0.03 (KS 0.07) | **0.46 (KS 0.29), alert** |
| Categories of purchased products | 0.07 (JS 0.11) | 0.06 (JS 0.11) |

- **Video Games**: no alert; recommended categories move slightly more than purchased ones (0.11
  vs 0.07) and the score distribution is stable.
- **Toys and Games**: two alerts. The categories of the recommended products move (PSI 0.20) and
  the reranker scores drop (mean 0.151 → 0.122, PSI 0.46), while the categories that customers
  buy are stable (PSI 0.06). The model, not the demand, drifts 6 months after the cutoff, which is
  consistent with the horizon analysis of step 2: it is the signal to retrain. The report takes
  36 min and 12 GB of RAM on Toys and Games.

- **Docker Compose**: `docker compose up --build` was verified on empty volumes with
  `AMAZON_CATEGORIES=Video_Games,Toys_and_Games`: images build in 2.5 min, the one-shot bootstrap
  downloads the dataset, embeddings, SASRec and reranker artifacts of both categories from W&B,
  builds the product categories and indexes 25,612 + 162,035 products in Qdrant in 3 min 22 s;
  the API is healthy about 20 s later and holds both shops in 2.9 GB. Every block answers for both
  shops, an unknown category returns 404, Prometheus scrapes the API (metrics labelled by `shop`)
  and Grafana provisions the dashboard. The API healthcheck allows 5 min of start-up.

## Known limitations

- **Ratings as purchases, 5-core filter**: a rating is a proxy for a purchase, and the 5-core
  filter is computed by the dataset authors over the whole period, so the sets of customers and
  products carry some information from after the cutoff. The metadata has the same catalog bias
  (only products that are eventually rated are listed), which flatters any new-item boost.
- **One validation window**: hyperparameters are chosen on the 180 days before the cutoff. On Toys
  and Games that window contains Christmas and its ranking of the models does not hold on test;
  rolling or seasonally matched validation windows would make the choices more robust.
- **Sampled evaluation on Toys and Games**: every Toys and Games score, the reranker training
  window and the drift report use a fixed sample of 25,000 customers (of 130,498 in test). The
  bootstrap intervals account for the sampling noise, but small differences (SASRec vs
  popularity) remain inconclusive.
- **Reduced SASRec grid on Toys and Games**: 4 variants instead of 8 (training window all /
  730 days), because each variant costs about 45 min of GPU on the 142k-product catalog.
- **Reranker on Toys and Games**: the candidates only contain 4.5% of the test purchases and the
  training window gives 2,939 positives; better candidate generation (more SASRec candidates,
  seasonal popularity) is the main lever, before any feature work.
- **Shopping mode is not evaluated offline**: its lists come from models evaluated on customer
  histories; a basket is scored as if it were bought on the cutoff day, in the order the products
  were added. Its monitoring is limited to the Prometheus counters (`block="session-…"`).
- **Near-duplicate filter**: its threshold is tuned with a metric that can only penalise it
  (purchases of a second edition count as hits) and it lowers test nDCG@10 by up to 3.8% on Video
  Games; its benefit is not measured. It relies on the 20 product categories: two near-identical
  products in different categories, or both in "Other", are never filtered.
- **Frozen state**: the API serves the state at the cutoff; there is no online update and no
  automatic retraining when the drift alert fires.
- **Resources**: the Toys and Games service needs about 8.5 GB of RAM at load time (3 GB steady),
  its reranker and drift steps 11–12 GB; latency is measured on a single laptop CPU.
- **Kaggle runs cannot read notebook secrets** when pushed through the API, so W&B artifacts are
  logged from the local machine after `fetch_kaggle_output.py`, not from the kernel itself.

## Project structure

```
src/shoprec/
  config.py      settings per category (AMAZON_CATEGORY, AMAZON_CATEGORIES), params overrides
  data/          download (5-core + metadata), Parquet conversion, temporal split, user sampling
  features/      candidate generation, point-in-time features, product categories
  models/        popularity, co-occurrence, embeddings, similar products, SASRec, reranker
  evaluation/    Recall/nDCG/coverage, protocol (overall, warm, new items), paired bootstrap
  serving/       recommendation service, multi-category FastAPI app, Qdrant store
  monitoring/    Prometheus metrics (per shop), drift (PSI, Jensen-Shannon, KS)
app/             Streamlit shop: category picker, shopping mode (search + basket), customer mode
scripts/         CLI entry points (one per step + analyses), all with --category
kaggle/          kernel template (the build/<category> folders are generated)
configs/         params.toml (hyperparameters, per-category overrides)
results/         <category>/metrics.json, reranker.json, latency.json, drift.json, ...
docker/          Dockerfiles, Prometheus config, Grafana provisioning and dashboard
tests/           100 tests (metrics, split leakage, models, reranker, API, shopping mode, UI, config, drift)
```

## License

See [LICENSE](LICENSE). Amazon Reviews 2023 is distributed by the McAuley Lab for research use.
