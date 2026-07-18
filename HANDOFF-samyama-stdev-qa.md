# HANDOFF — Samyama-graph `stDev` numeric QA (pick up in a fresh conversation)

**Created 2026-07-18.** Parked deliberately, per the paper21 expansion plan. This is a small, self-contained
task; everything you need is below.

## Context (why this exists)
Paper 21 (`samyama-research/papers/paper21-numeric-oracle/`, arXiv submit/7840099, cs.DB) is a condition-aware
oracle for differential testing of SQL aggregates. Its central finding: the float64 relative error of an
aggregate `f` under algorithm `A` obeys `rel_err <= C_A(n,u) * kappa_f^p`; the **textbook one-pass** variance
`(sum x^2 - (sum x)^2/n)/n` is `p=2` (catastrophic cancellation on near-constant columns) while **Welford /
two-pass** is `p=1`. Across 8 SQL engines / 4 classes, **ClickHouse is the sole one-pass engine** (varPop
p=2.05); everyone else is stable. On a large-offset column ClickHouse returns stddev=0, corr=NaN, wrong-sign
regr_slope — this is documented (ClickHouse ships `varPopStable` etc.), not a bug.

Natural question the user asked: **does our own engine, Samyama-graph, have this hazard?**

## What is already established (code read, 2026-07-18)
Samyama-graph implements Cypher `stdev` (sample) and `stdevp` (population) — registered in
`samyama-graph/src/query/executor/operator.rs` (aggregate names ~line 1318; state at ~3303/3390).
The implementation (`operator.rs:3529-3535`) is **TWO-PASS and numerically STABLE**:

```rust
let n = values.len() as f64;
let mean = values.iter().sum::<f64>() / n;                          // pass 1
let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>();  // pass 2: deviations, no cancellation
let denom = if *population { n } else { (n - 1.0).max(1.0) };
(variance / denom).sqrt()
```

Because it subtracts the mean **before** squaring, it does NOT have ClickHouse's one-pass cancellation → it is
`p=1`, stable. **So Samyama is on the safe side; there is (per the code) no correctness bug to fix.**

Minor, non-correctness observations:
- It materializes **all values in a `Vec<f64>`** (O(n) memory), not a streaming Welford accumulator. A
  streaming Welford/two-pass would be a memory/perf improvement — a candidate OSS "good-first-issue", NOT a
  correctness fix.
- `mean` uses recursive `sum()` (not Kahan); fine — the two-pass structure is what gives stability.

## The task (for the fresh conversation)
1. **Empirically confirm stability with the oracle** (don't trust the code read alone). Feed Samyama a
   near-constant float column via Cypher and compare `stDevP` to the exact rational value:
   - Bring up Samyama (RESP `:6379`, HTTP `:8080`): `cd samyama-graph && cargo run`. Or drive in-process via
     `QueryExecutor` / the Python SDK (`samyama` wheel — see reference_samyama_sdk memory).
   - Create N nodes with a property `x = offset + small_spread` (sweep offset 1..1e9, so kappa_V ~ 1..1e9),
     `RETURN stDevP(n.x)`. Compute the exact population stdev with `oracle.exact_var` + sqrt (this repo:
     `dbms_ws/numeric-semantics-oracle/src/oracle.py`). Fit the exponent p (reuse `run_variance.fit_p`).
   - **Expected: p ~ 1 (stable), rel_err tiny even at kappa_V=1e9.** If instead it blows up (p~2) — contradicting
     the code read — that IS a real bug: log a GitHub issue on the OSS repo (github.com/samyama-ai/... ,
     GitHub-first per `feedback_sg_github_first`) and fix TDD (95%+ coverage rule).
2. **Decide the paper footnote.** If confirmed stable, optionally add a ONE-PARAGRAPH "generality beyond SQL"
   note to paper21: "we applied the oracle to our own graph engine's Cypher `stDev` and measured it stable
   (p~1)." **Keep it a footnote, not a headline** — graph≠SQL is a category mismatch, and we are the authors
   (COI). **Disclose the VaidhyaMegha affiliation** if included. Do NOT make Samyama a matrix engine.
3. **Optional OSS improvement:** file a good-first-issue for streaming Welford (memory), clearly labelled
   perf-not-correctness.

## Pointers
- Oracle + harness: `dbms_ws/numeric-semantics-oracle/` (oracle.py, run_variance.py, engines*.py). Engines up
  via `docker compose up -d` (+ `-f docker-compose.phase1.yml` for QuestDB/MonetDB).
- Samyama stdev: `samyama-graph/src/query/executor/operator.rs:3529`.
- Paper: `samyama-research/papers/paper21-numeric-oracle/` (status: submitted).
- Memory: `project_paper21_numeric_oracle` (full history: re-scope, Phases 1-3, this handoff).
- Rails: a high `p` is a documented design choice, not a bug; keep Samyama a footnote; OSS = GitHub-first + TDD.
