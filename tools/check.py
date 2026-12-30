"""Exit 0 if the dev recall of the graph is not more than 0.02 below plain search, else exit 3."""
import json, sys
a = json.load(open("results/dev-experiment-qwen3.5-9b.json", encoding="utf-8"))["answers"]
plain, graph = (sum(r["recall"] for r in a[n]) / len(a[n]) for n in ("plain", "no repairs"))
print(f"check: recall of plain {plain:.4f}, no repairs {graph:.4f}")
sys.exit(0 if graph >= plain - 0.02 - 1e-9 else 3)
