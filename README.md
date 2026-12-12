# CrowdFlow

A prototype for stadium crowd management, built for the Sports Innovation
Hackathon, Riyadh 2026. It placed in the **top 200 of about 1,500 entries**.

CrowdFlow estimates how many people are in each stadium zone from video. Three
rule-based agents then propose safety, crowd-flow and concession actions, and an
orchestrator approves or denies each one. The results appear on an operations
dashboard and in a bilingual (Arabic/English) fan web app.

![Operations dashboard and fan app](docs/screenshots/dashboard-and-fan-app.jpg)

## The problem

At a big match, staff can't watch every camera at once. Crowds build up at
gates, concourses and food areas, and a dangerous crush or a slow exit can form
in minutes. Fans, meanwhile, don't know which gate, food stand or toilet is
least crowded.

## How it works

1. **Vision.** Zones get their counts from recorded video clips, or from a
   crowd simulator when there is no clip. The pipeline counts people with
   YOLOv8n and switches to MOG2 background subtraction for dense crowds
   (100 or more people). Gate zones count people
   in and out with ByteTrack tripwires, and Farneback optical flow gives crowd
   direction and speed.
2. **Messaging.** Smoothed zone counts are published on Redis Pub/Sub.
3. **Agents.** Three rule-based agents read the zone data and propose actions.
4. **Orchestrator.** Every 2 seconds it resolves the proposals in a fixed
   priority order and approves or denies each one.
5. **Output.** FastAPI streams zone data and decisions over WebSockets to the
   operations dashboard and the fan web app.

The demo uses **recorded video clips** and a **crowd simulator**, not live
stadium cameras. The agents use **thresholds and rules, not an LLM**.

## Architecture

```mermaid
flowchart LR
    V["Recorded video clips"] --> P["Vision pipeline<br/>YOLOv8n or MOG2, ByteTrack, optical flow"]
    P --> R["Redis Pub/Sub<br/>zone updates"]
    SIM["Crowd simulator"] --> R
    R --> S["Safety agent"]
    R --> F["Crowd Flow agent"]
    R --> C["Concession agent"]
    S --> O["Orchestrator<br/>priority and conflict rules, every 2 s"]
    F --> O
    C --> O
    O --> A["FastAPI + WebSockets"]
    R --> A
    A --> D["Operations dashboard"]
    A --> W["Fan web app (AR/EN)"]
```

### The agents

| Agent | What it does |
|---|---|
| **Safety** (highest priority) | Raises alerts at three density levels (warning, standstill, crush risk), plus emergency, evacuation and medical alerts |
| **Crowd Flow** | Suggests rerouting and balances load across gates |
| **Concession** | Changes prices and offers flash deals based on zone occupancy and match events |

Rules the orchestrator applies:

- Priority is always Safety, then Crowd Flow, then Concession.
- No price increase or flash deal in a zone at standstill or worse.
- No rerouting into a zone that is already slow or worse.
- A medical emergency overrides everything else.
- At most one action per zone every 8 seconds, plus a cooldown per action type,
  and no repeat of an action that is still active.

### The fan web app

Fans get live zone status and can ask questions about food, toilets, crowds,
halftime, the end of the match, directions and safety, in Arabic or English.
Answers come from keyword matching against the current zone data.

## Stack

| Layer | Technology |
|---|---|
| Vision | YOLOv8n (Ultralytics), OpenCV MOG2, ByteTrack, Farneback optical flow |
| Backend | FastAPI, Uvicorn, WebSockets |
| Messaging | Redis Pub/Sub |
| Data | Pydantic schemas, EMA smoothing, stale-feed monitor |
| Frontend | Plain HTML and JavaScript |
| Language | Python 3.9+ |

## How to run

### Prerequisites

- Python 3.9+
- Redis (a `docker-compose.yml` is included)
- Video clips: `run_demo.py` reads the files named by `video_source` in
  `config/zones.json` (under `feeds/`). They are not in the repo;
  [data/videos/README.md](data/videos/README.md) lists free sources of crowd
  footage.
- YOLOv8n weights (`ultralytics` downloads `yolov8n.pt` on first run)

### Setup

```bash
git clone https://github.com/AliAA1444/CrowdFlow-Hackathon.git
cd CrowdFlow-Hackathon

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

docker compose up -d          # or: redis-server --daemonize yes

python run_demo.py
```

```bash
python run_demo.py --loop             # loop the videos 5x (needs ffmpeg)
python run_demo.py --no-calibration   # keep the manual YOLO/dense calibration
```

### Endpoints

| URL | Description |
|-----|-------------|
| `http://localhost:8000/dashboard` | Operations dashboard |
| `http://localhost:8000/fan` | Fan web app (AR/EN) |
| `http://localhost:8000/docs` | API documentation |
| `http://localhost:8000/api/zones` | Zone data (JSON) |
| `http://localhost:8000/api/health` | Health check |

### Demo scenarios

```bash
# Halftime rush
curl -X POST http://localhost:8000/api/demo/trigger-halftime

# Density spike at one zone
curl -X POST "http://localhost:8000/api/demo/trigger-emergency?zone_id=zone_north_gate&density=6.2"

# End-of-match exit surge
curl -X POST http://localhost:8000/api/demo/trigger-endmatch

# Medical emergency override
curl -X POST http://localhost:8000/api/demo/trigger-medical \
  -H "Content-Type: application/json" \
  -d '{"zone_id": "zone_north_concourse", "reason": "Fan collapse near Section 12"}'

# Reset
curl -X POST http://localhost:8000/api/demo/reset
```

## Results

- Top 200 of about 1,500 entries at the Sports Innovation Hackathon, Riyadh 2026.
- 10 zones on the stadium map, 3 agents and 1 orchestrator on a 2-second
  cycle.
- Heavy inference runs on at most 3 zones at a time.
- 66 tests cover the vision and core code (calibration, pipeline, gate counter,
  smoothing, optical flow).

Count accuracy has not been measured against labelled data.

## Screenshots

Fan app answering questions from live zone data (from the demo video):

![Demo: fan questions and answers](docs/screenshots/demo.gif)

| Medical emergency: safety override in the decision log | Evacuation alert on the fan app |
|---|---|
| ![Medical emergency](docs/screenshots/medical-emergency.jpg) | ![Evacuation alert](docs/screenshots/evacuation-alert.jpg) |

## Roadmap

- Connect real camera feeds instead of recorded clips.
- Add a step where staff acknowledge or dispatch an action.
- Measure people-count accuracy against labelled footage.
- Add tests for the agents and the orchestrator.

## Project structure

```
├── agents/                 # Rule-based agents
│   ├── base_agent.py       # Base class with Redis pub/sub lifecycle
│   ├── safety_agent.py     # Density levels and emergency escalation
│   ├── crowd_flow_agent.py # Rerouting and gate balancing
│   ├── concession_agent.py # Pricing and fan offers
│   ├── orchestrator.py     # Priority and conflict resolution
│   ├── agent_runner.py     # Agent evaluation loop
│   └── cooldown_manager.py # Per-zone and per-action cooldowns
├── vision/                 # Computer vision pipeline
│   ├── pipeline.py         # YOLO/dense switching per zone
│   ├── density_estimator.py# MOG2 background subtraction estimator
│   ├── gate_counter.py     # ByteTrack tripwire IN/OUT counter
│   ├── flow_analyzer.py    # Farneback optical flow
│   └── cross_calibrator.py # YOLO ↔ dense count calibration
├── core/                   # Shared infrastructure
│   ├── schemas.py          # Pydantic ZoneUpdate model
│   ├── smoothing.py        # EMA smoothing
│   ├── redis_publisher.py  # Zone data publisher
│   ├── staleness.py        # Stale-feed monitor
│   └── zone_state_cache.py # In-memory zone state cache
├── backend/main.py         # FastAPI: WebSocket + REST endpoints
├── dashboard/index.html    # Operations dashboard
├── fan-webapp/index.html   # Fan web app (Arabic/English)
├── config/zones.json       # Zone and video configuration
├── config.py               # Settings and thresholds
├── run_demo.py             # One-command demo launcher
├── docker-compose.yml      # Redis service
└── requirements.txt
```

## License

Copyright (c) 2026 Ali Alkhamees. All Rights Reserved.
