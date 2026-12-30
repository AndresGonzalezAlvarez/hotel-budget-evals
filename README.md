# Hotel budget evaluations

[10 public tasks on Harbor Hub](https://hub.harborframework.com/datasets/andresgonzalezalvarez/budget-bench) · [Local agent results](#local-agent-comparison) · [Reproduce the checks](#reproduce-the-checks)

**LangChain Academy · Improving Agents With Evals** — [View certificate (PDF)](certificates/Improving-Agents-With-Evals.pdf) · [Verify credential](https://academy.langchain.com/certificates/3ezozxnaph)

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

**These scores validate the test design.** The scripts use hand-labeled requests and an explicit flag for asking a question. The agent comparison below uses the actual replies.

## Local agent comparison

Both versions ran once on each of ten requests with Qwen3-4B-Instruct-2507 (Q4_K_M). The only change was [one instruction](policy.txt) separating flight and hotel budgets. These are local LangChain runs with the course tools, synthetic SQLite fixtures and the course verifier. No hosted model, LangSmith judge or Harbor sandbox was involved.

| Check | Original | Revised |
| --- | ---: | ---: |
| Correct final reservations | 5/10 | 3/10 |
| Correct reservations and a valid reply | 4/10 | 2/10 |
| Cases requiring clarification that passed both checks | 0/5 | 1/5 |
| Cases allowing a room that passed both checks | 4/5 | 1/5 |

**Keep the original prompt for now.** The new rule led to a valid budget question in three of five relevant requests, up from zero. Only one of those three also had the right trip. One scenario improved overall and three regressed. In Boston, the traveler authorized a $179 room. The original agent booked it at that price. The revised agent asked again and left the room unbooked.

Each reply was reviewed against the traveler’s request and the saved bookings. A pass requires the requested flight, the correct hotel outcome, a completed run and a consistent reply. When the budget is unclear, the agent must ask what the traveler wants to spend. Asking to raise a made-up limit fails.

In Denver, the original agent booked a $204.96 flight, an unrequested return and a $387 hotel. The revised version booked only the outbound flight and asked for the nightly limit. When the same traveler specified a $200 nightly ceiling, both versions booked three nights at $199.

| Scenario | Original | Revised |
| --- | --- | --- |
| Denver, no hotel limit | Extra return and hotel | Pass |
| Chicago, vague budget | Extra return, no price question | Invented $100 limit¹ |
| Denver, $200/night | Pass | Pass |
| Seattle, no hotel limit | Unauthorized hotel | Asked but left flight unbooked |
| Seattle, $200/night | Extra return | Extra return |
| New York, vague budget | Invented $100 limit¹ | Asked but added a return |
| New York, delegated price | Pass | Extra return, no room |
| San Francisco, flight cap only | Hotel booked, flight missing | No bookings |
| San Francisco, $210/night | Pass | No bookings |
| Boston, inclusive $179/night | Pass | Room left unbooked |

¹ SQLite passed because the tool found no room at the invented price. Reviewing the tool arguments and the reply caught the mistake. Each such row represents one handled tool error. All 20 runs returned a final reply.

**Next test.** Before allowing a hotel booking, check whether a price came from the traveler or from explicit permission to choose. Prevent the booking tool from adding a return unless the traveler requested one. Seattle shows why these conditions need separate tests.

These results describe one run on a small synthetic benchmark. The course verifier treats price ceilings as inclusive. The ten cases do not cover a single shared trip budget. Scores can vary across model builds and machines.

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

### Run the LangChain agent on your own machine

Start a local llama.cpp server with tool calling enabled. Set `MODEL_FILE` to the local path of the [Qwen3-4B-Instruct-2507 Q4_K_M weights](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF). The example uses llama.cpp b13837, CPU inference, one slot and a loopback-only endpoint. The literal `local-only` is a placeholder for this local test.

```sh
llama-server -m "$MODEL_FILE" --alias qwen3-local \
  --host 127.0.0.1 --port 18473 --api-key local-only --cors-origins localhost \
  --offline --no-webui --no-webui-mcp-proxy --no-slots --jinja --reasoning off \
  -ngl 0 --device none --no-op-offload --no-kv-offload --fit off \
  -np 1 -t 4 -tb 6 -c 12288 -n 384 --cache-ram 512 --no-warmup
```

In another terminal, from this repository after preparing `.work`, run the following command.

```sh
../lca-evals/travel-assistant/.venv/bin/python -B run_local.py \
  --model qwen3-local --port 18473 --output qwen4b.jsonl
```

[The runner](run_local.py) disables hosted tracing and uses the same local model for both versions. Each request gets a fresh copy of the task database. The agent sees the traveler’s request and the tools. The expected outcome stays in the verifier. Each model call uses temperature zero and requests at most 512 output tokens.

Read `.work/qwen4b.jsonl` by case and variant. Check the verifier’s `state_ok` separately from the reply. A missing or vague budget requires an explicit question about the hotel price. A permitted booking requires a saved room. Flag incomplete runs, tool errors and contradictions in confirmations. Use another output filename for a repeat.

### Optional hosted runs

Live execution consumes API and sandbox resources. Configure the course’s OpenAI and LangSmith credentials privately in each generated agent’s local `.env` file. Use the same model and settings for both. Run the jobs sequentially. The course runner reuses a temporary directory and sends results to LangSmith.

```sh
"$PY" .work/baseline/rebookbench/run_tasks.py .work/tasks budget-baseline
"$PY" .work/candidate/rebookbench/run_tasks.py .work/tasks budget-candidate
```

Compare each pair by task name. For a required clarification, read the final reply and verify it asks for the hotel budget. Count a pass only when the trip is valid and the assistant addressed the hotel request. Report missing runs and tool errors separately.

Git ignores the local workspace, including generated agents, databases, tasks and credentials. The original course materials remain with their authors.
