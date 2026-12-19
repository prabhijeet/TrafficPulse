# TrafficPulse 🚦

**An end-to-end applied AI prototype for adaptive traffic signal control: simulation, process mining, forecasting, a rule-based controller, and an LLM assistant over the results**

TrafficPulse simulates a 3-intersection urban road network, analyses the resulting event logs, trains a model to forecast queue lengths, uses those forecasts to adapt signal timing, and lets a user ask questions about the results in natural language.

In a single 24-hour simulated run (one seed, identical vehicle demand for both controllers), the adaptive controller reduced the weighted mean wait time by 13.1% and the maximum wait time by 32.9% compared with a fixed-timer baseline. These are promising prototype findings, not evidence of real-world performance (see [Limitations](#limitations-and-future-improvements)).

**Highlights** (Python, SimPy, pm4py, scikit-learn, ChromaDB, Streamlit, Groq)

- Simulation-based digital twin prototype of a 3-intersection network (SimPy, about 18,500 vehicles per simulated day), with pm4py process mining and pandas bottleneck analysis to locate the congested junction.
- Random Forest queue forecasting (MAE 0.38 cars, R² 0.38) feeding an ML-informed, rule-based signal controller. On identical simulated demand it cut the weighted mean wait by 13.1% against a fixed timer (single seed; the gain comes mainly from INT_2, while INT_1 got 2.5% worse).
- LLM assistant (GPT-OSS 120B via Groq) with 8 tool-calling functions and ChromaDB RAG over a signal-policy document, plus a Streamlit dashboard for traffic patterns, bottlenecks, forecasting performance and controller comparison.

---

## Results

Single 24-hour simulated run (seed 42), adaptive controller vs. fixed-timer baseline. Both runs receive the same externally generated vehicles, routes and travel times; only the signal controller differs.

| Metric | Fixed Timer | Adaptive Controller | Change |
|---|---|---|---|
| Weighted mean wait time (mean over all departure events, primary) | 8.679 s | 7.539 s | **−13.1%** |
| Unweighted mean wait time (mean of the 3 intersection means) | 8.525 s | 7.564 s | −11.3% |
| Maximum wait time | 49.98 s | 33.52 s | **−32.9%** |
| Departure events (crossings) | 25,952 | 25,952 | 0.0% |
| INT_1 average wait | 7.575 s | 7.768 s | +2.5% |
| INT_2 (bottleneck) average wait | 10.267 s | 7.252 s | **−29.4%** |
| INT_3 average wait | 7.734 s | 7.673 s | −0.8% |

How to read these numbers:

- **Primary metric.** The weighted mean averages over every departure event. The unweighted mean (mean of the three intersection averages) is reported as a secondary figure.
- **Identical demand.** Each arrival stream and each vehicle has its own random generator seeded from the base seed, so both controllers face the same 18,495 vehicles with the same arrival times, routes and travel times. A check over the full 24 hours found no differences in origin, arrival time, route or inter-intersection travel time. Both runs have the same number of departure events, so throughput did not change; the gain is in waiting time.
- **One run, one seed.** There is no confidence interval, so small differences (for example INT_1 +2.5% and INT_3 −0.8%) cannot be separated from simulation noise.
- **INT_1 got slightly worse while INT_2 improved substantially.** The simulator treats each intersection independently (no road capacity or spillback between them), so the INT_1 increase has not been explained and is reported as observed. The overall gain comes mainly from INT_2.
- **Maximum wait is not lower everywhere.** The network maximum (49.98 s to 33.52 s) is the INT_2 maximum. At INT_1 the maximum rose from 30.0 s to 31.87 s and at INT_3 from 30.0 s to 31.41 s, so the maximum-wait reduction applies to INT_2 only.

---

## Why this project exists

Many traffic-control demos either simulate without learning, or train a model without anything to act on. This project closes the loop: the simulation produces event logs, the logs are analysed and used to train a forecaster, the forecaster informs a controller, and the controller's behaviour is measured against a baseline and then explained in plain language.

The simulation exists because the data had to come from somewhere. TrafficPulse uses simulated traffic only; it does not use live sensors. The transferable part is the architecture: simulation, data analytics, predictive ML, automated decision-making, RAG, and tool calling combined in one pipeline.

---

## Architecture

```
Layer 1:  Simulation-based digital twin (SimPy) → generates traffic event logs
Layer 2:  Visualization (matplotlib)            → sanity-checks the simulation
Layer 3A: Process mining (pm4py + pandas)      → activity sequences and bottleneck analysis
Layer 3B: Forecasting (scikit-learn)           → predicts queue length at the next arrival
Layer 4:  Adaptive controller                   → ML-informed, rule-based signal timing
Layer 5A: LLM assistant (Groq, tool calling)   → natural-language Q&A over structured results
Layer 5B: RAG knowledge base (ChromaDB)        → retrieves signal-policy text
Layer 6:  Dashboard (Streamlit)                → interactive view of historical results
```

### Network design

```
         North                      North
           ↓                          ↓
West → [INT_1] ←──────────────→ [INT_2] → East
                                    ↕
                                 [INT_3]
                                    ↕
                                  South
```

- **INT_1** — western entry/exit, 2-phase signal
- **INT_2** — central junction, main bottleneck, 3-phase signal
- **INT_3** — southern branch, 2-phase signal
- 6 flow labels (FLOW_1 to FLOW_6), assigned by the simulator according to where a vehicle entered the network or which intersection it came from

---

## Technology stack

| Technology | Role |
|---|---|
| Python 3.12 | Core language |
| SimPy | Discrete-event simulation |
| pandas / numpy | Data engineering and bottleneck analysis |
| pm4py | Process mining (Directly-Follows Graph) |
| scikit-learn | Random Forest forecasting |
| matplotlib / plotly | Visualization |
| Groq API + GPT-OSS 120B (`openai/gpt-oss-120b`) | LLM assistant with tool calling |
| Ollama + Mistral 7B | Earlier local LLM implementation (optional) |
| ChromaDB + all-MiniLM-L6-v2 | RAG vector database and embeddings |
| Streamlit | Dashboard |

---

## Key design decisions

### Simulation-based digital twin prototype

TrafficPulse is a simulation-based digital twin *prototype*, not a fully connected digital twin. The traffic is generated by a discrete-event simulation (SimPy), where car arrivals and signal changes drive the clock. There is no live traffic-sensor, camera, or signal-controller data. The event log has the shape a real sensor feed could have, which is what lets the analysis and control layers be built and tested without hardware. Connecting it to real data is listed under future work.

### Process mining

The six flow IDs are **assigned by the simulator** and written into the log; pm4py does not discover them. A flow ID labels an event by where the vehicle entered the network or which intersection it came from (see `get_flow_id` in `simulation/traffic_sim.py`); it is not a full route. The process-mining step works like this:

- Each vehicle ID is a **case**, and its chronologically ordered events form a **trace**.
- The activities are `car_arrived` and `car_departed` (not intersection-specific).
- pm4py builds a **Directly-Follows Graph (DFG)** showing which activity follows which, and how often.
- **Bottleneck analysis is a separate step done with pandas.** It groups wait times by intersection, approach, hour, and flow ID to find where congestion is worst. It is not a pm4py algorithm.

Because the activity names are the same at every intersection, the DFG is simple. Intersection-specific activity names would make it more informative.

### Forecasting with a Random Forest

The model predicts **the queue length recorded at the next arrival event for the same intersection and approach**. It does not predict queue length a fixed number of minutes ahead.

Why a Random Forest here:

- It suits structured, tabular data with a mix of numeric and numerically encoded categorical features.
- It captures non-linear relationships without feature scaling.
- As an ensemble of trees, it reduces the variance of any single tree.
- It provides feature importances (`queue_length` is the largest at about 0.49).
- It trains in seconds at this dataset size.

No other algorithms were benchmarked, so there is no claim that a Random Forest is better than the alternatives. Details are in [Forecasting model](#forecasting-model).

### Rule-based adaptive controller (not reinforcement learning)

The controller is an ML-informed, rule-based system. The Random Forest supplies per-approach queue predictions, and hand-written rules choose the phase and green time. Nothing is learned from rewards. Details are in [Adaptive controller](#adaptive-controller).

### LLM: from local Mistral to Groq

The first assistant ran locally on Ollama with Mistral 7B. It was not reliable at tool calling: it picked the wrong tools, parsed multi-tool requests poorly, and confused units. The assistant was moved to the Groq API with `openai/gpt-oss-120b`, which supports native tool calling. Both implementations are in the repository. The Groq API key is read from the `GROQ_API_KEY` environment variable and is never stored in the code.

---

## Forecasting model

| Item | Value |
|---|---|
| Model | `RandomForestRegressor`, 100 trees, `max_depth=10` |
| Target | queue length at the next arrival at the same intersection and approach |
| Features (13) | encoded intersection, approach, phase, flow ID; current queue length; hour, minute of day, rush-hour flag, sin/cos of hour; rolling average queue over the last 5, 10, 15 arrivals |
| Encoding | categorical columns are mapped to integers before training |
| Split | random 80/20 (20,752 training rows, 5,189 test rows) |
| Test MAE | 0.381 cars |
| Test RMSE | 0.744 cars |
| Test R² | 0.377 |

How to read the metrics:

- **MAE** is the average absolute error in cars. Here, predictions are off by about 0.38 cars on average.
- **RMSE** is the square root of the mean squared error. It penalises large misses more than MAE.
- **R²** is the share of the variance in the target that the model explains compared with always predicting the mean. An R² of 0.377 does **not** mean 38% accuracy. It means the model explains roughly 38% of the variation in queue length.

Known limitations of this model:

- The train/test split is **random**, although the data is time-ordered. A chronological split would be a more honest test of forecasting.
- There is no naive baseline (for example "next queue = current queue") for comparison.
- The model is trained on logs from the fixed-timer simulation but used inside the adaptive controller, which produces different traffic dynamics.
- At inference the controller passes a **fixed flow ID (`FLOW_1`)** for every approach as a simplification, although flow ID is a training feature.

---

## Adaptive controller

At each signal decision, for each intersection:

1. **Predict.** The Random Forest predicts a queue length for each approach.
2. **Score phases.** A phase's score is the sum of the predicted queues of the approaches that get green in that phase.
3. **Choose.** The phase with the highest score is selected.
4. **Break ties.** If scores are equal (within 0.01), tie-breaking rules apply. They run in this order, and **later rules can override earlier ones**:
   - **Level 1 (INT_2 only):** prefer the BRANCH phase, then the NS phase.
   - **Level 2 (INT_1 and INT_3):** prefer the phase whose approach has waited longest since it last had green.
   - **Level 3 (rush hours):** among tied phases, prefer EW during 07:00–09:59 and NS during 16:00–19:59. This overrides the result of Level 1 or 2.
   - **Level 4:** if the chosen phase is the one that just ran and another tied phase exists, switch to the other one.
5. **Set the green time.** Duration is the phase's base duration plus a load bonus: `bonus = clamp((phase_score / average_phase_score − 1) × 5, 0, 10)` seconds. The result is limited by the configured minimum (10 s; 15 s for INT_2's BRANCH phase) and maximum (90 s) green times.

Things the controller does **not** do: it does not learn from rewards, it does not coordinate between intersections, and it does not enforce a maximum wait or emergency-vehicle priority. The policy document describes some rules of that kind as intended behaviour, but they are not implemented in the simulation.

---

## LLM assistant: RAG and tool calling

The assistant uses two different mechanisms for two different kinds of information:

| | Tool calling | RAG |
|---|---|---|
| Used for | structured simulation results (wait times, queues, comparisons) | unstructured policy text (`docs/traffic_policy.md`) |
| How | the model requests a Python function; the function computes the answer from data | the question is embedded and the most similar policy chunks are added to the prompt |
| Example | "Which intersection has the longest waits?" | "How does the agent break ties?" |

Both are intended to ground answers in real data and documents. Neither guarantees the model will not make mistakes, so answers should still be checked against the dashboard.

### Tool calling

- **Eight predefined tools** in `llm/tools.py`: `get_intersection_status`, `get_signal_history`, `explain_congestion`, `get_agent_comparison`, `get_flow_analysis`, `get_rush_hour_summary`, `get_worst_approaches`, `get_network_summary`.
- **Schemas.** Each tool has a name, a description, and a JSON input schema. They are converted to the OpenAI-compatible function format that the Groq API expects.
- **Dispatcher.** `dispatch_tool()` maps a tool name and its arguments to the matching Python function and returns a JSON/text string. Unknown tools return an error message.
- **Agentic loop.** `run_agentic_loop()` calls the model; if the model finishes with tool calls, it runs them, appends the results (truncated to 2,000 characters) and calls the model again, until the model returns a final answer.
- **Caching.** The simulation log is loaded once into memory and reused, so repeated tool calls do not re-read the CSV from disk.

### RAG

| Setting | Value |
|---|---|
| Source document | `docs/traffic_policy.md` |
| Chunking | fixed-size characters: 500 per chunk, 50 overlap, breaking at a newline where possible |
| Chunks indexed | 21 |
| Embedding model | `all-MiniLM-L6-v2` (ChromaDB default, runs locally), 384 dimensions |
| Vector database | ChromaDB persistent store in `data/chroma_db` |
| Index / similarity | ChromaDB HNSW index with **squared Euclidean (L2) distance** (lower is closer), not cosine similarity. Collection configuration checked locally: `space=l2`, `ef_construction=100`, `ef_search=100`, `max_neighbors=16` |
| Retrieval | top-k chunks; the default in `rag.py` is 3, and the assistant requests 2 |
| Injection | retrieved text is appended to the user's message before the model call |

Current limitations of the RAG system:

- There is **no relevance threshold**, so the top-k chunks are always returned even if they are weak matches.
- The index is built once and **not rebuilt automatically** when the policy document changes. Delete `data/chroma_db` to rebuild.
- Chunking is character-based (500 characters), so a rule can be split across chunks, and retrieval was checked only with a handful of manual test queries.
- Retrieval quality is imperfect. In manual tests, "How does the agent break ties between phases?" returned the green-time calculation chunk first and only one of the four tie-breaking chunks. "How does the agent handle rush hour traffic?" returned the general agent-decision chunk instead of the rush-hour section. "What is the maximum wait time a car can experience?" returned the not-implemented policy chunk, and "maximum wait constraint" returned the green-time limits table (maximum *green* time) first.
- Only the top 2 chunks are passed to the model, so an answer can rest on a partial view of a rule. Retrieval was not tuned further.
- The policy document describes some behaviour that is not implemented (see above), so an answer drawn from it can describe intended rather than actual behaviour.

### Conversation memory

- **Terminal assistant** (`python -m llm.assistant_api`): keeps the full message history, so follow-up questions work.
- **Dashboard chat tab**: keeps a visual chat history in the Streamlit session, but each question is sent to the model on its own (`ask_once`). The model does not see earlier messages, so follow-up questions that depend on earlier answers do not work yet.

---

## Dashboard

The Streamlit dashboard visualises **historical simulation results**, not live traffic. It has five tabs:

1. **Network overview** — headline metrics, per-intersection wait and queue figures, arrivals per hour, and average queue length per hour.
2. **Process mining** — flow distribution, a wait-time **bottleneck heatmap** (intersection × hour), and the pm4py **process map** (the DFG).
3. **ML model** — Random Forest metrics, **feature importance**, and the **predicted-versus-actual** scatter plot.
4. **Agent performance** — fixed timer vs. adaptive controller comparison charts and a before/after animation (built from the two simulation logs: queues are hourly averages from the logs, the INT_2 signal light shows the logged phase at the start of each hour, and the moving dots are only illustrative).
5. **LLM assistant** — chat interface.

A note on counts: the baseline simulation logged 60,905 events, of which 9,000 are signal changes. The rest are 25,953 arrival events and 25,952 departure events for **18,495 unique vehicles**. A vehicle can pass through several intersections, so each vehicle can produce several arrival and departure events. "Departure events" in the results table are crossings, not vehicles.

The dashboard reads its numbers from files produced by the pipeline: the ML tab from `data/processed/model_metrics.json` (written by `python main.py --train`), and the agent-performance tab from `baseline_summary.json` and `adaptive_summary.json` (written by the two runs). If a file is missing, the tab shows a message telling you which command to run instead of showing placeholder values.

**Metric definitions.** *Weighted mean wait* is the mean over all departure events (the primary metric). *Unweighted mean wait* is the mean of the three intersection averages (secondary). *Unique vehicles*, *arrival events* and *departure events* are reported separately, as defined above.

---

## Testing and validation

There is **no automated test suite** (the `tests/` folder is empty). Validation so far was manual and falls into three separate kinds:

- **ML evaluation:** MAE, RMSE and R² on a held-out random test split, plus feature-importance and predicted-versus-actual plots.
- **Controller evaluation:** baseline vs. adaptive comparison from one simulation run each (`python main.py --evaluate`). That both runs receive identical vehicles, arrival times, routes and inter-intersection travel times was checked over the full 24 hours with temporary scripts that are not part of the repository; recomputing the headline metrics from the raw logs gave the same values.
- **LLM and RAG checks, done by hand during development:** individual tool calls, five RAG retrieval test queries (`python -m llm.rag`), a mock test that RAG context reaches the model from the dashboard path, LLM integration runs with Groq, and manual checks of the dashboard.

None of this amounts to production-level validation.

---

## Limitations and future improvements

Current limitations are described in the sections above. Planned and possible improvements:

- Explore **reinforcement learning** for adaptive signal control.
- Explore **self-hosted LLMs** for more control over infrastructure and data privacy.
- Integrate **live traffic sensors, camera feeds, and physical signal information** to build a connected digital twin.
- Improve process mining with **intersection-specific activity names**.
- **Compare alternative forecasting algorithms** and use chronological validation with a naive baseline.
- Evaluate controllers over **multiple seeds** (each with identical demand for both controllers), with confidence intervals.
- Improve RAG retrieval quality, add **relevance filtering** and automatic **index management**.
- Add **conversational memory** to the dashboard assistant.
- Explore **server deployment, authentication, role-based access control, monitoring, and security**.
- Add **safety constraints** and extensive validation before any real-world traffic-control use.

---

## Project structure

```
TrafficPulse/
├── simulation/         # SimPy digital twin
│   ├── config.py       # Network settings, signal phases, arrival rates
│   ├── traffic_sim.py  # SimPy processes: signals, cars, event logger
│   └── run_simulation.py
├── mining/             # Process mining and bottleneck analysis
│   ├── process_miner.py   # pm4py DFG
│   └── bottleneck.py      # pandas analysis
├── forecasting/        # ML model
│   ├── features.py
│   ├── train_model.py
│   └── predict.py
├── agent/              # Adaptive signal controller
│   ├── fixed_timer.py
│   ├── adaptive_agent.py
│   ├── evaluate.py
│   └── metrics.py      # metric definitions and summary files
├── llm/                # LLM assistant + RAG
│   ├── tools.py        # 8 tool definitions and dispatcher
│   ├── assistant.py    # Ollama + Mistral 7B (local, earlier version)
│   ├── assistant_api.py# Groq + GPT-OSS 120B (current)
│   └── rag.py          # ChromaDB RAG pipeline
├── visualization/      # Plots + dashboard
│   ├── plot_queues.py
│   ├── animate.py
│   └── dashboard.py
├── docs/
│   └── traffic_policy.md  # RAG knowledge base
├── data/
│   ├── logs/           # traffic_log.csv, adaptive_log.csv (simulation output)
│   └── processed/      # features.csv, model.pkl, model_metrics.json, summary JSONs, metrics CSVs
├── results/
│   ├── plots/          # Generated charts
│   └── animation/      # before_after.gif
├── main.py             # Entry point — runs any layer
└── requirements.txt
```

---

## Setup

### Prerequisites

- Python 3.12
- Graphviz (for process-mining diagrams)
- Developed on macOS; runs on Linux with the same steps

### Installation

```bash
git clone https://github.com/prabhijeet/TrafficPulse.git
cd TrafficPulse
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Graphviz:

```bash
brew install graphviz        # macOS
sudo apt install graphviz    # Debian/Ubuntu
```

### Environment variables

```bash
export GROQ_API_KEY='your-groq-key'      # free tier at console.groq.com
```

The key is read from the environment and is never stored in the repository.

For the local LLM path (optional, earlier implementation):

```bash
brew install ollama
ollama pull mistral
```

---

## Usage

Run the full pipeline from scratch:

```bash
python main.py
```

Run individual layers:

```bash
python main.py --simulate    # generate traffic data
python main.py --visualize   # generate plots
python main.py --mine        # process mining
python main.py --train       # train ML model
python main.py --evaluate    # baseline + adaptive run + comparison (about 15 minutes, mostly the adaptive run)
python main.py --chat        # start LLM assistant
python main.py --dashboard   # launch web dashboard
python -m visualization.animate   # before/after animation (not part of main.py; run after --evaluate)
```

Launch the dashboard directly:

```bash
streamlit run visualization/dashboard.py
```

Start the assistant directly:

```bash
python -m llm.assistant_api   # Groq API version (recommended)
python -m llm.assistant       # local Ollama version
```

---

## LLM assistant — example questions

The assistant has eight tools over the simulation results and a RAG index over the signal-policy document. Questions it handles:

```
What is the status of INT_2?
Why was there congestion at INT_2 at 8am?
Compare the performance of INT_1 and INT_2
Give me a full summary of today's traffic
Is the adaptive agent actually helping?
Which traffic light causes the most delays?
How does the agent break ties between phases?
```

The first six are answered with tool calls over the data. The last is a policy question and uses the RAG path.

---

## License

MIT — see [LICENSE](LICENSE).
