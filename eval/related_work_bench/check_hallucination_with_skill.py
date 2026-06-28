import config
from verify_citations import verify_results

safe_model = "glm-5.1"
dirs = sorted([d for d in config.RESULTS_DIR.iterdir() if d.is_dir() and f"{safe_model}_with_skill" in d.name], key=lambda x: x.name, reverse=True)
if dirs: verify_results(dirs[0] / "results.jsonl")
