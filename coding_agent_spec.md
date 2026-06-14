# Coding Agent — Feature Specification

**Target model:** `mistral-small-latest`
**Domains:** games, audio, C, C++, Rust, GDScript, plus artist/composer authoring workflows
**Scope:** This document specifies twelve features across two layers — a reasoning/orchestration layer and a deterministic tooling layer. It is not exhaustive; features considered and deferred are listed in §8.

---

## 1. Overview

The agent is built on a small, fast model. The model is treated as a weak reasoner and a weak self-evaluator: it is good at filling structure, transforming code, and explaining diagnostics, and unreliable at long unguided planning or at judging its own output without external evidence. Every feature below is shaped by that assumption.

The twelve features fall into two layers:

- **Reasoning layer (orchestration)** — decides *when* and *how* to call tools, and how to react to their results. Five features: structured chain-of-thought, retrieve-then-reason, the ReAct loop, the generator/verifier split, and externally-grounded reflexion.
- **Tooling layer (deterministic)** — the exact, repeatable capabilities the reasoning layer drives. Seven features: the build/run/test harness, project-scoped retrieval (RAG), the real-time audio safety linter, DSP correctness verification, the cross-language FFI generator, the build-system co-pilot, and Godot scene/resource awareness.

The two layers are not independent. The reasoning layer is only as good as the ground truth it can check against, and most of that ground truth lives in the tooling layer. The dependencies are made explicit per feature and summarized in §3.

---

## 2. Design principles

These four axioms apply to every feature and should be the tie-breaker in any design decision.

1. **Ground reasoning in deterministic signals.** Truth about code comes from compilers, tests, sanitizers, and linters — not from the model's opinion of its own work. Wherever a judgment can be made symbolically, it is.
2. **Tool-first.** Push exact work into deterministic tools. The model orchestrates, explains, and repairs; it does not compute what a tool can compute.
3. **Narrow the model's job.** Prefer small, scoped sub-tasks, structured input and output, and retrieved context over asking the model to recall or plan broadly from parametric memory.
4. **Tight loops over long chains.** Iterate against real feedback in short cycles rather than emitting one long, unverified reasoning pass.

---

## 3. Architecture

```
        ┌─────────────────────────────────────────────────────┐
        │              Reasoning layer (orchestration)         │
        │                                                      │
        │   A1 Structured CoT     A2 Retrieve-then-reason      │
        │   A3 ReAct loop                                      │
        │   A4 Generator/Verifier   A5 Reflexion (grounded)    │
        └───────────────┬─────────────────────┬───────────────┘
                        │ reads/writes         │ grounds against
                        ▼                      ▼
        ┌─────────────────────────────────────────────────────┐
        │                  Shared task context                 │
        │  goal · retrieved context · artifacts · observations │
        │                   · failure log                      │
        └───────────────┬─────────────────────────────────────┘
                        │ invokes
                        ▼
        ┌─────────────────────────────────────────────────────┐
        │               Tooling layer (deterministic)          │
        │                                                      │
        │  T1 Build/Run/Test harness    T2 RAG index           │
        │  T3 RT-audio linter   T4 DSP verifier                │
        │  T5 FFI generator     T6 Build-system co-pilot       │
        │  T7 Godot scene/resource I/O                         │
        └─────────────────────────────────────────────────────┘
```

**Shared task context.** A single task object is the connective tissue between layers. It holds the goal, the context retrieved for this task, the artifacts generated so far, the observations returned by tools, and a running failure log of approaches already ruled out. Every reasoning step reads from it and writes back to it. This is implementation substrate, not a headline feature, but each feature's interface below is defined in terms of what it reads from and writes to this object.

**Key dependency edges.**

- A2 (retrieve-then-reason) consumes T2 (the RAG index). One is the reasoning discipline; the other is the infrastructure it reads.
- A3 (ReAct), A4 (generator/verifier), and A5 (reflexion) all ground against T1 (the harness) and, for audio work, T3 (the RT linter) and T4 (the DSP verifier).
- T1 is foundational: most reasoning-layer grounding flows through it. T2 is foundational: it feeds both A2 and the prompt-construction of every other reasoning step.

---

## 4. Reasoning layer

Each feature is specified with a consistent schema: purpose, interface (what it reads and produces), behavior, dependencies, why it fits the small-model constraint, and acceptance criteria. Ordering runs inner-to-outer: the reasoning shape first, then the loop, then the quality gates.

### A1 — Structured chain-of-thought

**Purpose.** Constrain the model's reasoning to a domain template so it fills slots rather than inventing an open-ended path that drifts.

**Interface.**
- Reads: the task goal, the active domain, and retrieved context from the shared object.
- Produces: a completed reasoning record matching a fixed schema for that domain.

**Behavior.** A library of per-domain checklists drives the reasoning step. For DSP work the template forces explicit answers to sample rate, buffer size, real-time safety, denormal handling, and edge cases before any code is proposed. Other domains (Rust ownership, Godot signals, build configuration) get their own templates. The model is prompted to complete the template, not to free-associate. Output is structured (see A-cross-cutting note below) so downstream steps and the router logic can read individual fields.

**Depends on.** A2 for the context that populates the template.

**Why it fits the constraint.** Free-form chain-of-thought degrades on a small model; a template converts reasoning into a fill-in task, which small models do reliably.

**Acceptance criteria.**
- Every domain template has all required fields populated before code generation is permitted.
- A missing or empty required field blocks progression and triggers re-prompting.

### A2 — Retrieve-then-reason

**Purpose.** Place the exact facts the model needs in front of it before it reasons, so it is not straining to recall APIs from weak parametric memory.

**Interface.**
- Reads: the task goal and the current code under edit.
- Produces: a curated context bundle (API signatures, doc snippets, relevant local code) written into the shared object, version-pinned to the project's actual dependencies.

**Behavior.** Before any reasoning or generation step, a retrieval pass queries the RAG index (T2) and the local codebase for the signatures and snippets relevant to the task, and injects only those into context. Retrieval is always ordered before reasoning in the pipeline — never concurrent, never after.

**Depends on.** T2 (RAG index).

**Why it fits the constraint.** Offloading recall to retrieval frees the model's limited context and capacity for the transformation it is actually good at, and cuts hallucinated API calls.

**Acceptance criteria.**
- No generation step runs without a retrieval pass having populated the context bundle first.
- Retrieved signatures match the pinned dependency versions, not the model's training-era recollection.

### A3 — ReAct loop

**Purpose.** Interleave a reasoning step with a real tool call and feed the actual result back, so reasoning is anchored to observed reality at every step.

**Interface.**
- Reads: the shared task object (goal, context, prior observations, failure log).
- Produces: an updated task object after each cycle, and a terminal result when the exit condition is met.

**Behavior.** Each cycle is reason → act (call one tool) → observe (write the tool's real output back) → repeat. Tool outputs — compiler diagnostics, test results, linter findings — are the observations, not the model's narration of what it thinks happened. The loop has a hard cycle budget and a defined exit condition (goal met and verification green).

**Depends on.** T1 primarily; any tool in the tooling layer can be the "act" target.

**Why it fits the constraint.** This is the highest-value reasoning feature for a small model: grounding each step in a real observation is what stops API hallucination and runaway drift.

**Acceptance criteria.**
- Each cycle records exactly one tool invocation and its verbatim result in the task object.
- The loop terminates on the exit condition or the cycle budget, never silently.

### A4 — Generator/verifier split

**Purpose.** Separate the component that produces code from the component that judges it, and make the judge symbolic wherever possible.

**Interface.**
- Generator reads: context bundle + reasoning record; produces a candidate artifact.
- Verifier reads: the candidate artifact; produces a pass/fail verdict plus machine-readable diagnostics.

**Behavior.** Generation and verification are distinct stages with distinct prompts (or, for verification, no model at all). The verifier prefers deterministic checks — does it compile, do tests pass, does the RT linter flag it — over any second LLM opinion. A verdict is a structured object, not prose. Only a passing verdict allows the artifact to be accepted.

**Depends on.** T1, T3, T4 as the symbolic verifiers.

**Why it fits the constraint.** A deterministic gate is worth more than a second pass of a weak model judging the first; the split keeps the quality bar outside the model.

**Acceptance criteria.**
- Verification verdicts are produced by deterministic tools whenever a deterministic check exists for the property in question.
- An artifact cannot be accepted without a passing verdict on record.

### A5 — Externally-grounded reflexion

**Purpose.** Generate, critique, and revise — with the critique anchored to real signals, never to the model's own sense of satisfaction.

**Interface.**
- Reads: the failing artifact and the verbatim diagnostics from the verifier (A4) / harness (T1) / linters (T3, T4).
- Produces: a revised artifact, plus an appended entry in the failure log describing what failed and what was changed.

**Behavior.** Reflexion runs only when verification is red. The exact diagnostics — not a paraphrase — are fed back with the artifact, and the model revises against them. The loop is "revise until the build is green," bounded by a retry budget. "Revise until the model feels good about it" is explicitly disallowed. Each iteration appends to the failure log so the model does not retry an approach already ruled out.

**Depends on.** A4, T1, and the relevant linters.

**Why it fits the constraint.** A weak model critiquing itself is the blind leading the blind; binding the critique to compiler/test/linter output makes the loop reliable.

**Acceptance criteria.**
- Reflexion is never invoked on a green verdict.
- Every revision cycle is driven by verbatim external diagnostics and logged to the failure log.
- The loop respects its retry budget and reports failure rather than looping indefinitely.

**A-cross-cutting note (structured I/O).** Reasoning-layer outputs (A1 templates, A4 verdicts, A5 logs) are emitted as structured records so that loops, gates, and logging can read individual fields rather than parsing prose.

---

## 5. Tooling layer

Same schema. Foundational infrastructure (T1, T2) is specified first; domain capabilities follow.

### T1 — Closed-loop build/run/test harness

**Purpose.** Turn the model's guesses into iteration against the real compiler and runtime. This is the single biggest quality multiplier in the system.

**Interface.**
- Input: a build target and a change set.
- Output: a structured result — `{ compiled: bool, diagnostics[], test_results[], runtime_signals[] }`.

**Behavior.** Compiles with sanitizers enabled — ASan, UBSan, and TSan for C/C++; `cargo test` plus miri for Rust — runs the resulting tests/binary, and parses all diagnostics into a machine-readable form. It is the primary grounding source for A3, A4, and A5.

**Depends on.** None (foundational).

**Why it fits the constraint.** It externalizes correctness entirely; the model never has to "decide" whether code is right.

**Acceptance criteria.**
- Returns structured, parseable diagnostics for every supported toolchain.
- Sanitizer findings appear in `runtime_signals` distinct from compile diagnostics.

### T2 — Project-scoped API retrieval (RAG)

**Purpose.** Index the specific APIs the project actually uses and serve only the relevant snippets, offsetting the model's limited context and weak recall.

**Interface.**
- Input: a query (task goal / symbol / concept).
- Output: ranked snippets — signatures, docs, local code — each tagged with its source and pinned version.

**Behavior.** Indexes the project's real surface: Godot, JUCE/CLAP/VST3, the exact crates in the lockfile, and engine headers. Snippets are version-pinned to the project's dependencies so retrieved signatures match what will actually compile.

**Depends on.** None (foundational); consumed by A2.

**Why it fits the constraint.** Retrieval replaces parametric recall, which is where small models hallucinate most.

**Acceptance criteria.**
- Returned signatures correspond to pinned dependency versions.
- Index covers all declared first-party and middleware dependencies.

### T3 — Real-time audio safety linter

**Purpose.** Flag operations that are illegal on an audio thread, deterministically, so the model only has to explain and fix.

**Interface.**
- Input: source files plus real-time-path annotations (attribute, comment marker, or config).
- Output: violations — `{ file, line, rule, severity, fix_hint }`.

**Behavior.** A static pass over code marked as audio-thread/RT (C, C++, Rust) that flags heap allocation, locks, syscalls, and unbounded loops. Detection is symbolic; the model's role is limited to explaining each violation and proposing an RT-safe alternative.

**Depends on.** None; used as a verifier by A4/A5.

**Why it fits the constraint.** The hard part (detection) is deterministic and offloaded; the model does only the part it is good at.

**Acceptance criteria.**
- Zero false negatives for allocation/lock/syscall in an RT-annotated path on the test corpus.
- Emits machine-parseable findings consumable by the verifier.

### T4 — DSP correctness verification with visualization

**Purpose.** Catch numerically subtle audio bugs that pass ordinary tests but show up in a signal's spectrum.

**Interface.**
- Input: a DSP unit under test.
- Output: measured frequency response, THD, NaN/denormal/clipping checks, and rendered waveform/spectrum plots.

**Behavior.** Generates standard test signals — impulse, sine sweep, white noise — pushes them through the DSP code, computes the metrics, and renders plots inline. Numeric checks (NaN, denormals, clipping) produce pass/fail verdicts usable by the verifier; plots are for the human in the loop.

**Depends on.** T1 to build the unit under test.

**Why it fits the constraint.** Converts a perception problem ("does this sound/behave right") into deterministic measurements the model can react to.

**Acceptance criteria.**
- Flags NaN, denormals, and clipping deterministically.
- Produces a frequency-response and spectrum plot per analyzed unit.

### T5 — Cross-language FFI / binding generator

**Purpose.** Automate the fiddly, error-prone boundary between Rust, C, and C++, and expose native code to Godot.

**Interface.**
- Input: the source-side declarations and the target language/binding kind.
- Output: generated `bindgen`/`cbindgen` configs, `extern "C"` shims, and GDExtension bindings.

**Behavior.** Generates the boundary glue, handling ownership and lifetime concerns across the seam, then hands the result to the harness for a compile check. Generation plus an immediate compile verification is the core loop — never generation alone.

**Depends on.** T1 (compile check), T2 (signatures).

**Why it fits the constraint.** Boundary code is highly structured and template-friendly, and the compile gate catches what the model gets wrong.

**Acceptance criteria.**
- Generated bindings compile under T1 before being accepted.
- Ownership/lifetime handling across the seam is explicit in the generated shim.

### T6 — Build-system co-pilot

**Purpose.** Manage the build configuration where a lot of time disappears.

**Interface.**
- Input: a build intent (add dependency, add target, set flags, add platform).
- Output: edited CMake/Meson/Cargo configuration plus a verification build result.

**Behavior.** Manages dependency declarations, link flags, and per-platform cross-compilation presets across CMake, Meson, and Cargo, using templates. Every change is followed by a verification build through T1.

**Depends on.** T1.

**Why it fits the constraint.** Build config is structured enough for templated generation, and the verification build provides the ground truth.

**Acceptance criteria.**
- Every config edit is followed by a passing verification build before acceptance.
- Cross-compilation presets exist per declared target platform.

### T7 — Godot scene/resource awareness

**Purpose.** Let the agent reason about and edit whole Godot projects, not just isolated GDScript.

**Interface.**
- Input: `.tscn` / `.tres` files and an edit intent.
- Output: parsed scene/resource model, and edited files preserving Godot's format.

**Behavior.** Parses and edits Godot's text-based scene and resource files directly — node tree, exported properties, signal connections, resource references — so project-wide changes stay coherent across scenes, scripts, and resources.

**Depends on.** None directly; pairs with the GDScript domain template (A1).

**Why it fits the constraint.** Gives the model accurate structural context instead of forcing it to infer project shape from scripts alone.

**Acceptance criteria.**
- Round-trips `.tscn`/`.tres` without corrupting format or breaking references.
- Edits to signals and exported properties are reflected consistently across referencing files.

---

## 6. How the layers compose — worked example

**Task:** "Make the `process()` audio callback in the Rust synth allocation-free."

1. **Retrieve-then-reason (A2 → T2):** the RAG index returns the relevant audio-trait signatures, the current `process()` body, and the RT-safety rule set; these are written to the task context.
2. **Structured CoT (A1):** the DSP template forces the model through sample rate, buffer size, RT safety, and denormals. It identifies a `Vec::push` and a `Mutex::lock` in the hot path.
3. **Generate (A4 generator):** produces a revised `process()` using a pre-allocated buffer and a lock-free SPSC queue.
4. **Verify (A4 verifier → T3 + T1):** the RT linter re-scans the annotated path and must return zero violations; the harness compiles and runs `cargo test` plus miri.
5. **Reflexion (A5), only if red:** if the linter still flags the path or a test fails, the verbatim diagnostics are fed back, the model revises, and the failure log records the rejected approach. The loop repeats until green, then the artifact is accepted.

Note how the harness (T1) and the RT linter (T3) — not the model — decide when the task is done.

---

## 7. Build sequencing

A dependency-aware order to build the system:

1. **Foundations:** T1 (harness) and T2 (RAG index). Nearly everything grounds against or reads from these.
2. **Inner reasoning:** A2 (retrieve-then-reason) and A1 (structured CoT) on top of T2.
3. **The loop:** A3 (ReAct) driving T1.
4. **Quality gates:** A4 (generator/verifier) and A5 (grounded reflexion).
5. **Domain tools as ReAct-callable verifiers/capabilities:** T3, T4, T5, T6, T7.
6. **Per-domain CoT templates (A1):** fill out the template library as each domain's tooling lands.

---

## 8. Considered and deferred

The following were evaluated and are out of scope for this spec, recorded here so the decision is explicit: orchestration-level expert router, self-consistency sampling, schema-constrained decoding as a standalone feature (partially folded into the A-cross-cutting structured-I/O note), the working-memory scratchpad as a headline feature (folded into the shared task context substrate), adaptive/interactive music authoring, asset-pipeline automation, and deterministic game bug-replay. Tree-of-thought and multi-agent debate are intentionally excluded at this model size unless an external branch/argument evaluator is available.
