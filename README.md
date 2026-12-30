# Small Model vs Big Model

**[Try the demo](https://huggingface.co/spaces/apiraj/job-ad-to-json)** | [Model](https://huggingface.co/apiraj/job-ad-extractor-lora) | [Dataset](https://huggingface.co/datasets/apiraj/job-ads-to-json)

Can a small open model, fine-tuned for one job, match a large one at lower cost?

The job: turn messy job ads in English and French into clean JSON.

```
cherche dev php symfony pour site e-commerce, cdd 8 mois, 2300 net par mois, sur lille
```
```json
{"skills": ["PHP", "Symfony"], "salary_min": 2300, "salary_max": 2300,
 "salary_period": "month", "contract": "fixed-term", "languages": []}
```

## Results

<!-- RESULTS -->

Measured on 90 test ads. Prices checked 2026-12-29. The large model's run is not finished yet.

| | untuned | fine-tuned |
|---|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` | `Qwen/Qwen2.5-1.5B-Instruct` |
| **F1, all facts** | **81.4%** | **94.3%** |
| 95% range | 78.6% to 84.3% | 92.5% to 95.9% |
| F1, hand-written ads | 79.5% | 90.5% |
| F1, synthetic ads | 82.3% | 96.0% |
| Skills F1 | 88.9% | 94.1% |
| Languages F1 | 61.8% | 98.8% |
| Salary fully right | 64.4% | 93.3% |
| Contract right | 58.9% | 84.4% |
| Whole ad right | 12.2% | 63.3% |
| Valid JSON | 100.0% | 100.0% |
| Seconds per ad | 0.49 | 0.45 |
| Cost per 1,000 ads | $0.058 | $0.053 |

<!-- /RESULTS -->

**F1** combines two things: how many facts the model found, and how many it made up. 100% is perfect.

## How it works

1. **Data.** `make_data.py` picks the facts first, then writes a messy ad around them, so the right answer is always known. No real ad is copied.
2. **Training.** `train.py` fine-tunes Qwen2.5-1.5B-Instruct with LoRA in a plain PyTorch loop, on a free Colab GPU.
3. **Comparison.** The untuned model, the fine-tuned model and a large model (gpt-oss-120b) get the same prompt and the same 90 test ads.
4. **Scoring.** `score.py` measures accuracy per field, speed and cost.

## Keeping the test honest

- The 60 synthetic test ads use layouts, wordings and 12 skills that never appear in training.
- The other 30 test ads were written one by one, apart from the script, with AI assistance. Their score is shown separately.
- Spellings such as "Postgres" and "PostgreSQL" count as the same skill for every model.
- An answer that is not valid JSON scores as if nothing was found.

## Limits

- All ads are synthetic or written for this project. Real ads will be harder.
- With 90 test ads, small gaps between models can be chance. The table gives a 95% range.
- The small model's cost assumes a rented T4 GPU that is always busy. With little traffic, paying per request can be cheaper.
- Speeds are not measured the same way: the small model handles 8 ads at once on a T4, the large one answers one request at a time over the internet.

## Run it

Open `run_on_colab.ipynb` in Google Colab, choose a T4 GPU, and run the cells in order.

Or on your own GPU:

```bash
pip install -r requirements.txt
python make_data.py
python train.py
python predict.py --name untuned
python predict.py --name fine-tuned --adapter adapter
export GROQ_API_KEY=...
python predict_api.py
python score.py
```

`pytest` runs the checks. They need no GPU.

## Files

| File | What it does |
|---|---|
| `common.py` | The prompt, the JSON format, reading model answers |
| `make_data.py` | Writes the synthetic ads |
| `train.py` | LoRA fine-tuning |
| `predict.py`, `predict_api.py` | Run the small and the large model |
| `score.py` | Scores, cost, results table, list of mistakes |
| `app.py` | Web demo |
| `publish.py` | Uploads dataset, model and demo to Hugging Face |
| `prices.json` | Prices used for the cost |
