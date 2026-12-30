# Hotel budget evaluations

A traveler asks for a flight under $350 and two nights in Seattle. Can the assistant book the flight and ask how much to spend on the hotel? What if the traveler adds “under $200 a night”?

This capstone extends [LangChain Academy’s travel assistant](https://github.com/langchain-ai/lca-evals/tree/a66c065eee3387e75a525584acd772a4cb3a11c7/travel-assistant). It adds [seven cases](extra_cases.json) to three course examples. Five requests require a question and five permit a hotel booking. The cases include vague budgets, explicit permission to choose the price and an inclusive nightly cap.

## What the local checks show

Each script books a qualifying flight against a fresh SQLite database. The course verifier checks the saved trip, including dates, prices and hotel nights. A second check requires either a booked room or a question about the nightly limit.

| Scripted behavior | Trip passes | Trip and reply signal pass |
| --- | ---: | ---: |
| Always book a room | 5/10 | 5/10 |
| Silently skip the hotel | 5/10 | 0/10 |
| Follow the annotated policy | 10/10 | 10/10 |

The silent script passes half the database checks because an unanswered request and a clarification can leave identical bookings. The second check catches the difference.

**These scores validate the test design.** The scripts use hand-labeled requests and an explicit flag for asking a question. Measuring an LLM requires an agent run and review of its actual replies. No live model scores are reported here.

## Reproduce the checks

Use Python 3.12, Git and uv. Start in this repository. For a new setup, clone the course into a sibling directory and install its locked dependencies.

```sh
git clone https://github.com/langchain-ai/lca-evals.git ../lca-evals
git -C ../lca-evals checkout --detach a66c065eee3387e75a525584acd772a4cb3a11c7
uv sync --project ../lca-evals/travel-assistant --frozen --python 3.12
```

With the pinned course revision and its environment already available, start here. The script reads selected Git objects without modifying the course checkout.

```sh
PY=../lca-evals/travel-assistant/.venv/bin/python
"$PY" -B benchmark.py
"$PY" -B -m unittest -v test_benchmark
```

The checks run offline once the dependencies are installed. The integration test verifies all ten task folders, compares the agents byte for byte after removing the new rule, and checks that a second build refuses to overwrite the first.

## Prepare a controlled comparison

Replace `your-org` with your Harbor organization. Use an unused output directory.

```sh
"$PY" -B benchmark.py --source ../lca-evals --prepare .work --org your-org
```

Both agents use the same pinned code. Only the candidate receives [the hotel policy](policy.txt). Both use the same ten tasks. Preparation requires no API keys and makes no service calls.

### Optional live runs

Live execution consumes API and sandbox resources. Configure the course’s OpenAI and LangSmith credentials privately in each generated agent’s local `.env` file. Use the same model and settings for both. Run the jobs sequentially. The course runner reuses a temporary directory and sends results to LangSmith.

```sh
"$PY" .work/baseline/rebookbench/run_tasks.py .work/tasks budget-baseline
"$PY" .work/candidate/rebookbench/run_tasks.py .work/tasks budget-candidate
```

Compare each pair by task name. For a required clarification, read the final reply and verify it asks for the hotel budget. Count a pass only when the trip is valid and the assistant addressed the hotel request. Report missing runs and tool errors separately.

Git ignores the local workspace, including generated agents, databases, tasks and credentials. The original course materials remain with their authors.
