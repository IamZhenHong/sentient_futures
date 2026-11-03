"""Download Qwen3-4B and its pre-fitted Neuronpedia J-lens into the HF cache."""
from huggingface_hub import hf_hub_download, snapshot_download

MODEL = "Qwen/Qwen3-4B"
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_DIR = "qwen3-4b/jlens/Salesforce-wikitext"
LENS_FILES = ["Qwen3-4B_jacobian_lens.pt", "Qwen3-4B_convergence.csv", "config.yaml"]

print("model:", snapshot_download(MODEL), flush=True)
for f in LENS_FILES:
    print("lens:", hf_hub_download(LENS_REPO, f"{LENS_DIR}/{f}"), flush=True)
print("DONE")
