# PatchGraph

PatchGraph answers questions that need facts from several documents, and when an answer fails, it finds the missing link, repairs its fact graph with proof, and tests the repair before saving it.

```mermaid
flowchart TD
    Q[Question] --> S[Graph search] --> A{Can the AI answer?}
    A -- yes --> R[Answer]
    A -- no --> D[Diagnosis: which fact is missing, and why?]
    D -- in the graph, but search missed it --> G[Add its passage and ask again]
    D -- not in the documents --> N["I don't know"]
    D -- in a passage, but not in the graph --> P[Proposed repair with an exact quote]
    P --> G
    P --> C1{Check 1: does the quote prove the fact?}
    C1 -- no --> X[Rejected]
    C1 -- yes --> C2{Check 2: are earlier correct answers still correct?}
    C2 -- no --> X
    C2 -- yes --> V[Saved in the graph]
    V -. undo .-> U[Marked as undone]
```

To see three real examples step by step, download this repository and open [demo/index.html](demo/index.html) in a browser.

## Result in short

**The saved repairs did not improve new questions.** On the 45 test questions that were kept apart for this check, exact, F1 and recall were the same with and without the repairs.

A different part may help a little: looking for the missing fact after a failure and asking again. It raised the graph system from 26% to 30% exact answers and broke no correct answer.

### All 100 test questions

| System | Exact | F1 | Recall | All found | Mean tokens |
|---|---:|---:|---:|---:|---:|
| Plain search | 24.0% | 31.3% | 67.5% | 33.0% | 941 |
| Graph, no repairs | 26.0% | 31.2% | 67.8% | 37.0% | 1,041 |
| Graph + unchecked repairs | 26.0% | 31.8% | 68.1% | 37.0% | 1,042 |
| Graph + checked repairs | 26.0% | 31.2% | 67.8% | 37.0% | 1,043 |
| Plain search + search again | 25.0% | 33.3% | 68.7% | 35.0% | 1,830 |
| Graph + search again | 30.0% | 36.1% | 70.6% | 39.0% | 2,048 |
| Graph + checked repairs + search again | 31.0% | 37.1% | 70.6% | 39.0% | 1,988 |
| Correct passages given (for reference) | 35.0% | 45.7% | 100.0% | 100.0% | 711 |

- **Exact**: the answer is the same as a correct answer. **F1**: how many words they share.
- **Recall**: the part of the needed passages that the system used. **All found**: questions where it used all of them.
- A search returns 5 passages. "Search again" can add more, so those systems used up to 6.
- **Mean tokens**: AI tokens for one question. The tokens to build the graph and to check repairs are not included.

### Fair comparisons

Each row changes one thing. The range in brackets is the 95% range. It is calculated on whole groups of related questions (30 groups), because related questions succeed and fail together.

| All 100 questions | Change in exact | Change in F1 | Fixed | Broken |
|---|---|---|---:|---:|
| Graph against plain search | +2.0 points (-3.2 to +8.2) | -0.1 (-7.2 to +6.6) | 5 | 3 of 24 |
| The same, both with search again | +5.0 (-1.2 to +12.8) | +2.8 (-4.7 to +10.3) | 9 | 4 of 25 |
| Graph: search again against one search | +4.0 (0.0 to +9.5) | +4.9 (+1.1 to +10.1) | 4 | 0 of 26 |
| Graph + search again: checked repairs against no repairs | +1.0 (0.0 to +3.5) | +1.0 (0.0 to +3.5) | 1 | 0 of 30 |

| Only the 45 new questions | Change in exact | Change in F1 | Fixed | Broken |
|---|---|---|---:|---:|
| Graph against plain search | +2.2 points (-8.0 to +12.8) | +2.8 (-8.1 to +13.7) | 4 | 3 of 14 |
| The same, both with search again | +6.7 (-4.8 to +19.5) | +6.7 (-6.0 to +19.3) | 6 | 3 of 14 |
| Graph: search again against one search | +4.4 (0.0 to +11.9) | +5.1 (0.0 to +12.3) | 2 | 0 of 15 |
| Graph + search again: checked repairs against no repairs | **0.0 (0.0 to 0.0)** | **0.0 (0.0 to 0.0)** | 0 | 0 of 17 |

## What the results show

- **Repairs did not carry over.** The system proposed 7 repairs and saved 6. They changed the passages of only 1 of the 45 new questions, and no answer score.
- **The one question that a repair fixed was its own.** The saved fact was almost the full answer to the question that caused it. This is not proof that repairs help in general.
- **Graph search was not clearly better than plain search.** Both ranges include zero.
- **Search again may give a small gain.** On all questions it fixed 4 answers and broke none, for about twice the tokens.
- **The checks had little to do in the test.** Check 1 rejected one repair because the quote was not an exact copy, although the passage supports the fact. In the practice run, check 1 rejected 7 of 9 repairs. Check 2 rejected nothing in both runs.
- **It notices when a fact is missing, but it is also too careful.** For 20 questions, the passage with the answer was removed, and the graph system with search again said "I don't know" 16 times. With the passage in place, it still said this for 6 of the same 20.

## Limits

- There are only 100 test questions, chosen because they share facts with each other. The set was cut from 200 before any graph score was seen, but the larger set had been scored earlier with an older model, once with plain search and once with the correct passages given.
- **A larger test was started and not finished.** It has the same 100 questions and 100 more, a repeat run that measures chance, and 40 questions with the answer removed. It reached its time limit before the final answers, so it has no scores. The code and the questions are here, and the settings are the same.
- Each system ran once.
- The answers come from a local 9B model. It gets only 35% exact even with the correct passages.
- Only 7 repairs were proposed, which is too few for a strong conclusion about repairs.
- The search covers only the 1,427 passages that come with these questions. Do not compare the scores with published ones.

## How it works

1. **Build the graph.** A language model reads each passage and writes facts as subject, relation, object. Names with almost the same meaning are linked.
2. **Search.** Plain search joins vector search and keyword search, then sorts the passages with a reranker. Graph search starts from those passages and from facts that look like the question. The score then flows along the links to passages that the question does not mention.
3. **Answer.** The model answers from 5 passages, or names the first missing fact.
4. **Diagnosis.** The system looks for this fact and gives one of three reasons: the search missed it, it is not in the graph, or it is not in the documents.
5. **Repair.** If a passage holds the fact but the graph does not, the model proposes the new link with a quote.
6. **Check 1, proof.** The quote must be an exact copy from the passage, and the model must agree that it proves the fact.
7. **Check 2, regression test.** Earlier correct answers must stay correct with the new link.
8. **Undo.** Each saved repair has a number in the results file. `undo.py` marks it as undone there.

The questions are divided in two parts. The system can repair the graph on 55 "repair" questions. The other 45 are "new": they only use the repaired graph, so they show if a repair helps other questions.

## How to run it

You need Python 3.10 or newer. Run all commands in the main folder of the project.

### Tests (no models needed)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
```

### Look at the saved repairs

```powershell
.venv\Scripts\python undo.py results\test-experiment-qwen3.5-9b.json
```

Add a number at the end, such as `3`, to undo that repair. This marks it as undone in the results file, so it changes that file.

### The full experiment (Windows)

1. Download [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) for Windows and put its files in `tools\llama\`. This project used build b13804 with Vulkan.
2. Put these three files in `tools\models\`:

   | Use | File | Source |
   |---|---|---|
   | Answers and facts | `Qwen3.5-9B-Q4_K_M.gguf` (5.7 GB) | [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) |
   | Vectors | `mxbai-embed-large-v1-f16.gguf` (0.7 GB) | [mixedbread-ai/mxbai-embed-large-v1](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1) |
   | Reranking | `qwen3-reranker-0.6b-q8_0.gguf` (0.6 GB) | [ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF](https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF) |

3. Start the run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\run_all.ps1
   ```

The practice run and the 100-question test took about 6.5 hours on an RTX 5060 with 8 GB. The script then starts the larger test, `experiment.py --set full`, which needs at least 7 more hours. To leave it out, delete the two lines with `full` in the script. The script starts and stops the model servers itself. If it stops, start it again and it continues. It replaces `data\settings.json` and the results files with new ones.

The code can also use Google Gemini for the answers. For this, copy `.env.example` to `.env` and add a key. The published results do not use it.

## Project structure

```
patchgraph/      search, graph, repair, scores and the connection to the models
experiment.py    the main test: repairs, all systems, comparisons
run.py           run one system
tune.py          choose the graph settings on the practice questions
undo.py          show or undo saved repairs
tests/           20 tests that need no models
tools/           scripts for the full run on Windows
data/            100 test questions, the larger set of 200, 50 practice questions, chosen settings
results/         all answers, repairs and scores of both sets
demo/            one page with three examples
```

## Credits

- Questions and passages: [MuSiQue](https://github.com/StonyBrookNLP/musique) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), in the version from [HippoRAG](https://github.com/OSU-NLP-Group/HippoRAG). The files in `data/` hold a small part of it in a changed format.
- Search idea: [HippoRAG 2](https://arxiv.org/abs/2502.14802).

## License

The code has the [MIT license](LICENSE). The questions and passages from MuSiQue keep their own license, CC BY 4.0.
