<img align="left" width="108" height="108" alt="BlindMind logo" src="assets/icon.png">
<h3>BlindMind</h3>
<strong>Evolutionary Idea Generation via Blind Variation &amp; Selective Retention</strong><br>
<em>The personal, local-first alternative to FunSearch, AlphaEvolve, and EvoGens—built for human concepts, not code.</em>
<br clear="left">

<p>
  <a href="https://github.com/dcondrey/blindmind/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/dcondrey/blindmind/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/dcondrey/blindmind/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/dcondrey/blindmind/codeql.yml?branch=main&style=flat-square&label=CodeQL" alt="CodeQL"></a>
  <a href="https://scorecard.dev/viewer/?uri=github.com/dcondrey/blindmind"><img src="https://img.shields.io/ossf-scorecard/github.com/dcondrey/blindmind?style=flat-square&label=OpenSSF%20Scorecard" alt="OpenSSF Scorecard"></a>
  <a href="https://github.com/dcondrey/blindmind/blob/main/LICENSE"><img src="https://img.shields.io/github/license/dcondrey/blindmind?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square" alt="Python 3.11+">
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
