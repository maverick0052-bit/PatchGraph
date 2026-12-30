"""Show the saved repairs, or undo one.

python undo.py results/FILE.json       show the repairs that passed both checks
python undo.py results/FILE.json 3     undo repair number 3
"""
import json
import sys

from run import save


def undo(result, number):
    for entry in result["logs"]["checked"]:
        if entry["number"] == number and entry["status"] == "saved":
            entry["status"] = "undone"
            return entry
    raise SystemExit(f"There is no saved repair with number {number}.")


def active(result):
    """The facts that the graph must add to the extracted facts."""
    return [e["fact"] for e in result["logs"]["checked"] if e["status"] == "saved"]


if __name__ == "__main__":
    path = sys.argv[1]
    result = json.load(open(path, encoding="utf-8"))
    if len(sys.argv) > 2:
        undo(result, int(sys.argv[2]))
        save(path, result)
    for e in result["logs"]["checked"]:
        print(e["number"], e["status"], "|", " | ".join(e["fact"][:3]), "|", e["quote"])
