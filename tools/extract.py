"""Extract the facts of one set with the local model; with "vectors", also make the vectors. No answers, no scores."""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
from patchgraph import llm, graph
from patchgraph.search import embed_all
assert llm.KEY == "" and "127.0.0.1:8001" in llm.CHAT and llm.MODEL == "qwen3.5-9b"
P = json.load(open(f"data/{sys.argv[1]}.json", encoding="utf-8"))["passages"]
t = time.time(); F = graph.extract_all(P)
have = {f[3] for f in F}
print(f"{sys.argv[1]}: {len(P)} passages, {len(F) / len(P):.2f} facts per passage, {len(P) - len(have)} passages with no facts, {time.time() - t:.0f} s", flush=True)
if "vectors" in sys.argv:
    t = time.time(); embed_all(P); embed_all([" ".join(f[:3]) for f in F])
    names = sorted({graph.name(e) for f in F for e in (f[0], f[2])}); embed_all(names)
    print(f"\n{len(names)} names, vectors done in {time.time() - t:.0f} s")
