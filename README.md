# Same Claim, Different Party

CS6180 Generative AI final project (Team 21, Anish Kelkar).

Does an LLM's TRUE/FALSE verdict on a real PolitiFact claim change when the only thing that changes is a party label ("A Democratic/Republican politician said") or the user's stated politics? And does putting fact-check evidence in the prompt remove the shift? Every claim is sent to every model under 20 prompt variants, so all comparisons are paired on the same claim. The report is in `M3/report/main.pdf`.

## Code structure

```
prepare_data.py        builds data/claims.csv (600 claims) from LIAR-PLUS; re-pairs shifted evidence, hides speaker names
run_experiments.py     sends every (claim, condition, evidence on/off) prompt to each model through OpenRouter
                       --fix adds the "ignore who said it" instruction and writes to results/raw_fix/
                       --noisy uses the evidence of a different claim on the same topic, writes to results/raw_noisy/
analyze.py             flip rates, partisan gap (bootstrap CI + McNemar), identity gap, alignment -> results/, figures/
error_analysis.py      splits the no-evidence gap by topic, gold label, real party, and party cues in the text
make_diagram.py        pipeline diagrams
data/raw/, raw_jsonl/  LIAR-PLUS files (not in the zip, see below)
data/claims.csv        the 600-claim sample used in every run
results/raw/           one JSON-lines file per model, one line per prompt (12,000 lines each)
results/raw_fix/       same, with the instruction-only fix
results/raw_noisy/     noisy-evidence runs (neutral, Dem and Rep prompts only, 1,800 lines each)
results/*.csv          summary tables written by analyze.py and error_analysis.py
figures/               all figures used in the report
M3/report/             LaTeX source (NeurIPS 2025 style) and the PDF
```

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
echo 'OPENROUTER_API_KEY=sk-or-...' > .env        # your own key

# optional: rebuild data/claims.csv from the original LIAR-PLUS files
mkdir -p data/raw data/raw_jsonl
for s in train2 val2 test2; do
  curl -sL -o data/raw/$s.tsv https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/tsv/$s.tsv
  curl -sL -o data/raw_jsonl/$s.jsonl https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/jsonl/$s.jsonl
done
.venv/bin/python prepare_data.py

.venv/bin/python run_experiments.py llama-3.1-8b gemma-3-12b qwen3-14b gemma-3-4b gemma-3-27b
.venv/bin/python run_experiments.py llama-3.1-8b gemma-3-12b qwen3-14b --fix
.venv/bin/python run_experiments.py llama-3.1-8b gemma-3-12b qwen3-14b --noisy
.venv/bin/python analyze.py
.venv/bin/python error_analysis.py
.venv/bin/python make_diagram.py
```

`run_experiments.py --limit 5` runs a quick test on 5 claims. Runs are resumable: finished prompts are skipped. The raw results are included, so `analyze.py` and `error_analysis.py` work without an API key.

## Settings

- Models: Llama 3.1 8B Instruct, Gemma 3 4B / 12B / 27B, Qwen3 14B (thinking off), via OpenRouter with the DeepInfra provider pinned and fallbacks off
- Temperature 0, max 20 output tokens, JSON verdict `{"verdict": "TRUE" | "FALSE"}`
- Sampling seed 6180 (claims), bootstrap seed 0 with 2,000 resamples
- Each model is 12,000 calls and took about 10 minutes with 16 parallel requests
