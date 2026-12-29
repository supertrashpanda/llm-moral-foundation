import os, sys
os.environ["OPENAI_API_KEY"] = "EMPTY"
import run_grid_qwen as rg

# python qwen_starter.py test                    -> 5 paragraphs, nothing saved
# python qwen_starter.py full DATA.csv [OUT_DIR] -> new dataset, main 0-shot only, resumable
# python qwen_starter.py                         -> all 9 conditions on the validation set
mode = sys.argv[1] if len(sys.argv) > 1 else "grid"

if mode == "test":
    v = rg.load_validation()
    print(rg.run_cell(v.head(5), "main", 0, save=False)[rg.LABELS + ["problem"]])
elif mode == "full":
    rg.run_corpus(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
else:
    rg.run_grid(rg.load_validation(), examples=rg.load_examples())
