<img align="left" width="108" height="108" alt="BlindMind logo" src="assets/icon.png">
<h3>BlindMind</h3>
<strong>Evolutionary Idea Generation via Blind Variation &amp; Selective Retention</strong><br>
<em>The personal, local-first alternative to FunSearch, AlphaEvolve, and EvoGens—built for human concepts, not code.</em>
<br clear="left">
<hr>

<p>
  <a href="https://github.com/dcondrey/blindmind/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/dcondrey/blindmind/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/dcondrey/blindmind/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/dcondrey/blindmind/codeql.yml?branch=main&style=flat-square&label=CodeQL" alt="CodeQL"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/dcondrey/blindmind"><img src="https://img.shields.io/ossf-scorecard/github.com/dcondrey/blindmind?style=flat-square&label=OpenSSF%20Scorecard" alt="OpenSSF Scorecard"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square" alt="Python 3.11+">
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json&style=flat-square" alt="uv"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&style=flat-square" alt="Ruff"></a>
  <a href="https://github.com/dcondrey/blindmind/blob/main/LICENSE"><img src="https://img.shields.io/github/license/dcondrey/blindmind?style=flat-square" alt="License"></a>
</p>

<p>
  <a href="#getting-started">Getting Started</a> &bull;
  <a href="#how-it-works">How It Works</a> &bull;
  <a href="#cli-reference">CLI Reference</a> &bull;
  <a href="#workflows--features">Features</a> &bull;
  <a href="#prior-art--novelty">Prior Art</a> &bull;
  <a href="#contributing--license">Contributing</a>
</p>

---

**BlindMind** is a local-first lab notebook that applies **Blind Variation and Selective Retention (BVSR)** to your ideas. Feed it one or more seed concepts, and across each generation:

1. **Blind Variation:** A high-temperature LLM pass crosses and mutates concepts into novel candidates.
2. **Selective Retention:** A low-temperature LLM critic scores each candidate—optionally blended with your own human rating (`1–10`).
3. **Compounding Lineage:** Only concepts clearing the adaptive fitness bar survive to breed the next generation, building a searchable SQLite ancestry tree back to your original seeds.

> [!NOTE]
> Unlike automated code-discovery loops (FunSearch, AlphaEvolve) that rely purely on execution benchmarks, BlindMind keeps **you** in the loop alongside the AI critic—with zero cloud lock-in or hosted services.

---

## Getting Started

**Prerequisites:** Python **3.11+** and [uv](https://docs.astral.sh/uv/).

```bash
git clone [https://github.com/dcondrey/blindmind](https://github.com/dcondrey/blindmind)
cd blindmind
make install       # Sync dependencies via uv
make start         # Launch interactive menu

```

> [!TIP]
> On first launch, BlindMind automatically discovers environment API keys, initializes your local SQLite database, and offers to populate starter seed concepts.

---

## How It Works

BlindMind operates as a closed-loop evolutionary pipeline scoped per named `--project`:

```mermaid
flowchart LR
    subgraph Storage["Local SQLite Storage"]
        DB[(Seed & Lineage DB)]
    end

    subgraph Variation["Blind Variation (High Temp)"]
        direction TB
        Cross["Crossover<br/>(Smash concepts)"]
        Mut["Mutation & Wildcard<br/>(Lateral shifts)"]
    end

    subgraph Retention["Selective Retention"]
        direction TB
        Critic["Stage 1: AI Critic<br/>(Low Temp: Novelty, Feasibility, Utility)"]
        Human["Stage 2: Human-in-the-Loop<br/>(Interactive 1–10 Rating)"]
        Blend{"Composite Score<br/>&ge; Adaptive Threshold?"}
    end

    DB -->|Sample Parents| Variation
    Cross & Mut -->|Candidate Ideas| Critic
    Critic -->|Pass Bar| Human
    Human -->|Blended Fitness| Blend
    Blend -->|Yes: Persist & Breed| DB
    Blend -->|No: Prune| Trash([Discarded])

```

### Core Components

| Layer | Mechanism | Details |
| :--- | :--- | :--- |
| <sup>**1.**</sup>&nbsp;**Seed&nbsp;Database** | Async SQLite<br>(`SQLModel`&nbsp;/&nbsp;`SQLAlchemy`) | Tracks concepts, generations, tags, and full parent-child lineage isolated<br>per `--project`. |
| <sup>**2.**</sup>&nbsp;**Variation&nbsp;Engine** | High-temperature<br>LLM&nbsp;sampling |Combines disparate ideas (**Crossover**) or laterally mutates single concepts (**Mutation / Wildcard**). |
| <sup>**3.**</sup>&nbsp;**Retention&nbsp;Engine** | Dual-stage analytical<br>&amp;&nbsp;human&nbsp;scoring | **Stage 1** critiques novelty, feasibility, and utility; **Stage 2** blends your `1–10` rating (`0` to skip). |
| <sup>**4.**</sup>&nbsp;**Generational&nbsp;Loop** | Adaptive evolutionary<br>pressure | Survivors immediately persist and become parents; the system directive adapts<br>based on high-scoring traits. |

---

## CLI Reference

Run commands via `uv run blindmind <command>` (or directly as `blindmind <command>` when your virtual environment is active). Most commands accept `--project` / `-p` (defaults to `default`).

```bash
# Run 3 generations of 10 candidates with custom fitness threshold and temperature
uv run blindmind run 3 10 --threshold 6.5 --temperature 1.2 --model gpt-4o --project myidea

```

| Command | Description |
| --- | --- |
| `blindmind init` | Initialize the SQLite database |
| `blindmind run` | Start an evolutionary generation run |
| `blindmind list` | List stored concepts with filtering |
| `blindmind search <query>` | Search concepts by keyword, domain, tags, or fitness |
| `blindmind view <ID>` | Inspect full details and critique scores of a concept |
| `blindmind tree <ID>` | Trace full parent-child ancestry lineage |
| `blindmind stats` | View latent space and generation metrics dashboard |
| `blindmind projects` | List all named projects with summary statistics |
| `blindmind export [file]` | Export all concepts in a project to JSON |
| `blindmind import <file>` | Import concepts from a JSON file |
| `blindmind export-v1 <file> -p <project>` | Export using the `crosstalk.blindmind.v1` schema contract |
| `blindmind graph [file]` | Export lineage graph to GraphViz `.dot` format |
| `blindmind delete <ID>` | Delete a specific concept |
| `blindmind settings` | Inspect active configuration and model defaults |

| Flag | Shorthand | Description | Default |
| --- | --- | --- | --- |
| `--threshold` | `-t` | Minimum composite fitness score required to survive | `7.0` |
| `--temperature` | `-T` | LLM sampling temperature during mutation/crossover | `1.0` |
| `--model` | `-m` | Override the default LLM model | `gpt-4o-mini` |
| `--project` | `-p` | Target project namespace | `default` |

---

## Workflows & Features

### Search, Tagging & Portability

Attach comma-separated tags during seeding or retention, query your latent space, and back up or share projects as JSON:

```bash
# Filter high-fitness concepts within a specific domain
uv run blindmind search "quantum" --domain physics --min-fitness 7.0

# Export and import concept trees
uv run blindmind export my_ideas.json
uv run blindmind import seed_concepts.json   # Accepts full exports or [{domain, title, description}]

```

### Quality-of-Life Built-Ins

* **Short UUID Prefixing:** Reference any concept using just its leading characters (e.g., `blindmind view 8a2f`).
* **Pre-Flight Validation:** Verifies API keys and active seed counts before burning tokens.
* **Graceful Interrupts:** Pressing `Ctrl+C` mid-run safely checkpoints progress and marks the run `CANCELLED` without data loss.
* **Telemetry & Rotating Logs:** Displays token usage and latency per generation, backed by rotating logs in `data/blindmind.log`.

---

## Developer Tooling

#### Makefile Shortcuts

```bash
make install    # Sync dependencies via uv
make start      # Launch interactive CLI menu
make test       # Run pytest suite
make clean      # Remove .venv, caches, and local database

```

#### Linting, Formatting & Testing

```bash
uv run ruff check .           # Run linter
uv run ruff format --check .  # Verify code formatting
uv run pytest -v              # Run verbose test suite

```

---

## Prior Art & Novelty

> [!IMPORTANT]
> *"LLM as mutation/crossover operator, scored across generations"* is an established evolutionary paradigm—not a claim of invention here.

| System | Domain | Evaluator | Runtime Architecture |
| --- | --- | --- | --- |
| **[FunSearch](https://www.emergentmind.com/topics/funsearch-algorithm)** / **[OpenEvolve](https://github.com/celerycelery/openevolve)** | Code & algorithms | Automated program execution | Distributed / benchmark harness |
| **[EvoGens](https://arxiv.org/pdf/2605.30961)** | Scientific research ideas | Pure LLM critic (no human loop) | Research pipeline |
| **[Promptbreeder](https://arxiv.org/pdf/2309.16797)** / **[EvoPrompt](https://arxiv.org/abs/2309.08532)** | System & task prompts | Task accuracy metrics | Optimization script |
| **[genetic-mcp](https://github.com/andrasfe/genetic-mcp)** | Brainstorming | Secondary LLM evaluation call | MCP server (requires active agent host) |
| **BlindMind** | **Human-facing concepts** | **AI Critic + Human rating blend** | **Standalone local-first CLI + SQLite** |

**What makes BlindMind distinct:** Combining a zero-dependency local-first CLI (no hosted service or live MCP agent session required), durable per-project SQLite ancestry storage, and formula-blended human + AI fitness scoring specifically tailored to conceptual ideation.

---

## Contributing & License

* **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and pull request guidelines.
* **Community:** Please adhere to our [Code of Conduct](CODE_OF_CONDUCT.md).
* **Security:** Report vulnerabilities privately via [SECURITY.md](SECURITY.md) rather than opening public issues.
* **License:** Released under the [Apache-2.0 License](https://www.google.com/search?q=LICENSE).
