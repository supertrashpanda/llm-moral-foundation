## How to run this repo

This repo codes congressional speech paragraphs for moral rhetoric and the five moral foundations with four LLMs, and compares the results with three human coders and the eMFD dictionary. The test set is `data/test_full.csv` (250 paragraphs, three coders). Results from all four models are already saved in `runs/`, so you can skip step 1 and go straight to step 2 if you only want the tables and figures.

### Setup

```bash
pip install openai anthropic pandas tqdm krippendorff scikit-learn matplotlib python-dotenv
```

API keys: put `OPENAI_API_KEY=...` and `ANTHROPIC_API_KEY=...` in a `.env` file in this folder. **Never commit `.env`** (it is already in `.gitignore`).

### 1. Code the paragraphs with an LLM

Each model has one script, `run_grid_<model>.py`. The prompt (codebook) is in `prompt/` and is shared by all four models. Results are saved to `runs/<model>/`, one CSV per condition.

**GPT and Claude (API, costs money).** In a notebook or Python, from this folder:

```python
from run_grid_openai import *        # or: from run_grid_claude import *
v = load_validation()
run_cell(v, "main", 0)                       # baseline only: main prompt, 0-shot
run_grid(v, examples=load_examples())        # all 9 conditions (3 prompts x 0/2/5 shots)
```

`llm_moral_coding_main.ipynb` does the same for GPT step by step.

**Gemma and Qwen (open models, run on Roar).** These need a GPU and a vLLM server. The Slurm scripts start the server and then call the starter script:

```bash
sbatch run_job_gemma.sh      # Gemma
sbatch run_job.sh            # Qwen
```

The job scripts run a 5-paragraph test (`python gemma_starter.py test`). For the full run, remove `test` from the last `python` line. The paths in the job scripts point to Yunfan's Roar folder; change them to yours.

### Coding a new dataset (e.g. the full corpus)

Use `run_corpus` instead of `run_grid`. It only runs the baseline condition (main prompt, 0-shot), saves every 500 paragraphs, and writes to its own folder (`runs/corpus/<model>/` by default), so the validation results are never overwritten. The input CSV needs two columns: `para_id` (unique) and `text`.

```python
from run_grid_openai import *        # or run_grid_claude / run_grid_gemma / run_grid_qwen
run_corpus("data/full_corpus.csv")
```

For Gemma and Qwen on Roar, change the last `python` line of the job script to

```bash
python gemma_starter.py full data/full_corpus.csv      # or qwen_starter.py
```

and give the job more time (`#SBATCH --time`). If a run stops (time limit, API error, crash), run the same command again: it skips paragraphs already coded and retries the ones that failed. The combined result is `runs/corpus/<model>/main_0shot_corpus.csv`.

### 2. Make the tables and figures (no API key needed)

Run these after step 1, in this order:

| Step | What it does | How to run |
|---|---|---|
| Per-model tables | Table 1 (baseline vs. humans) and Table 2 (each condition vs. baseline) for one model | `python make_tables.py runs/gpt-6-luna` |
| Ensembles | Four 3-model majority-vote ensembles, each leaving one model out | `python make_ensembles.py` |
| Cross-model analysis | Agreement with human coders, coder-replacement test, cross-model agreement, Figures 3 and 4 | open `cross_model.ipynb` and run all cells |
| Dictionary comparison | eMFD vs. humans vs. LLMs (Mformer and MoralBERT can be added here) | open `against_conventional.ipynb` and run all cells |

Outputs go to `runs/<model>/`, `runs/ensemble/`, `runs/cross_model/` and `runs/against_conventional/`.

### Main settings

- **Baseline condition**: main prompt, 0-shot. The other 8 conditions are robustness checks.
- **Deterministic output**: temperature 0, seed 502 where the API supports it.
- **Labels**: `1 = present`, `0 = absent`. The "reverse" prompt asks the model to flip the codes, and the script flips them back, so every file uses the same scale.

## Next steps

### 1. Strengthen the validation

- **Expert adjudication.** Have a domain expert adjudicate disagreements between the LLM labels and the human majority vote, blind to the source of each label, as evidence of semantic validity.
- **Known-groups validity.** Test validity using speech types whose expected moral content does not depend on Moral Foundations Theory. For example, procedural speeches should contain little moral rhetoric, and tributes should more often invoke care.
- **Alternative metrics.** Compute PABAK.

### 2. Extend the comparison with existing computational measures

Add the pretrained classifiers Mformer and MoralBERT to the eMFD comparison, to test how well tools built on social-media text transfer to legislative speech.

### 3. Downstream analysis

- Code the full corpus.
- Run a **multiverse analysis**: estimate partisan differences in moral rhetoric across issue areas under each measurement method (individual coders, majority vote, each LLM, the ensemble, dictionaries and classifiers), and test whether the substantive conclusions depend on the method.
- Test further substantive theories, for example whether moral rhetoric rises before elections or differs between the House and Senate.


<img width="1512" height="891" alt="fig_design_grid" src="https://github.com/user-attachments/assets/995a50c6-4af3-4101-9c3f-3cacf1ba3171" />

<img width="2850" height="1692" alt="fig4_agreement_models" src="https://github.com/user-attachments/assets/73c0662e-1f44-4bf6-a72d-fced263c3774" />

