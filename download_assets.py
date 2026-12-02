"""Download the model (RECUR_MODEL, default Qwen3-4B), its pre-fitted
Neuronpedia J-lens and, for Qwen3-4B, the ALBERT control into the HF cache
(on the network volume)."""
import os
import sys

from huggingface_hub import auth_check, hf_hub_download, snapshot_download

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "recurrence"))
from common import LENS_REPO, lens_file_for  # noqa: E402  (one source for Neuronpedia's folder names)

MODEL = os.environ.get("RECUR_MODEL", "Qwen/Qwen3-4B")
name = MODEL.split("/")[-1]


def lens_files(model):
    f = lens_file_for(model)  # <dir>/jlens/Salesforce-wikitext/<Name>_jacobian_lens.pt
    d, base = f.rsplit("/", 1)
    return [f, f"{d}/{base.replace('_jacobian_lens.pt', '_convergence.csv')}", f"{d}/config.yaml"]


# Gated repos (Gemma, Llama): check access for every model before downloading anything.
everything = [MODEL] + os.environ.get("EXTRA_MODELS", "").split() + os.environ.get("PLAIN_MODELS", "").split()
denied = []
for repo in everything:
    try:
        auth_check(repo)
        print("access ok:", repo, flush=True)
    except Exception as e:  # GatedRepoError / RepositoryNotFoundError
        denied.append(repo)
        print("NO ACCESS:", repo, type(e).__name__, flush=True)
# Skip refused repos (the run scripts read /workspace/denied.txt); stop only if the main model is refused.
if os.path.isdir("/workspace"):
    with open("/workspace/denied.txt", "w") as fh:
        fh.write("".join(r + "\n" for r in denied))
if MODEL in denied:
    sys.exit(3)
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model"]

print("model:", snapshot_download(MODEL, allow_patterns=PATTERNS), flush=True)
for f in lens_files(MODEL):
    print("lens:", hf_hub_download(LENS_REPO, f), flush=True)
if name == "Qwen3-4B" or os.environ.get("WITH_ALBERT"):
    print("albert:", snapshot_download("albert/albert-xxlarge-v2", allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"]), flush=True)
for extra in [m for m in os.environ.get("EXTRA_MODELS", "").split() if m not in denied]:  # several models per pod
    print("extra model:", snapshot_download(extra, allow_patterns=PATTERNS), flush=True)
    for f in lens_files(extra):
        print("extra lens:", hf_hub_download(LENS_REPO, f), flush=True)
for plain in [m for m in os.environ.get("PLAIN_MODELS", "").split() if m not in denied]:  # no J-lens; may ship *.py
    print("plain model:", snapshot_download(plain, allow_patterns=PATTERNS + ["*.py"]), flush=True)
print("DONE")
