"""Run a project script with the local model only. The Gemini key is emptied here, inside Python,
because PowerShell deletes a variable that is set to an empty text."""
import os, runpy, sys
os.environ.update(GEMINI_API_KEY="", CHAT_URL="http://127.0.0.1:8001/v1", CHAT_MODEL="qwen3.5-9b")
sys.path.insert(0, os.getcwd())
from patchgraph import llm
assert llm.KEY == "" and llm.CHAT == "http://127.0.0.1:8001/v1" and llm.MODEL == "qwen3.5-9b"
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
