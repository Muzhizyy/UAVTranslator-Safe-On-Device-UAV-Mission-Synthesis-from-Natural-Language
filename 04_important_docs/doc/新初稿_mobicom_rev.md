# UAV-MemTune: Reliable On-Device UAV Mission Synthesis with Verified Compilation and Hierarchical Memory
> **Anonymous authors** (for double-blind review)  
> Code and data will be released upon acceptance.

## Abstract
Modern UAV operations increasingly rely on high-level, natural-language mission requests overlaid on overhead imagery (e.g., “inspect the transformers near the river, avoid the stadium no-fly zone, then loiter and return”). In practice, however, the UAV must execute a low-level *program*—a strict command list with numeric parameters that must satisfy hard safety and geometric constraints. A common approach is to call a cloud-hosted large language model (LLM) API and prompt it to generate commands. This workflow is fragile in two ways that matter in mobile/edge deployments: (i) sending aerial imagery and mission intent to the cloud raises privacy and compliance concerns, and (ii) mission generation becomes sensitive to network jitter, packet loss, and intermittent connectivity—exactly the conditions faced in disaster response, remote inspection, and contested environments.

We present **UAV-MemTune**, a mission-generation system designed for **edge-resident LLM inference**. UAV-MemTune factorizes the problem into a learned **Planner** that produces a structured *mission intermediate representation (IR)* and a deterministic **grounding–compilation–validation backend** that enforces strict syntax and safety constraints (e.g., no-fly zones). To improve reliability and reduce repeated edge inference cost, UAV-MemTune adds a **hierarchical memory** with two retrieval gates: (L1) whole-mission reuse of validator-certified solutions and (L2) fragment reuse of reusable plan templates. We further introduce an **offline rehearsal engine** that programmatically generates aligned supervised data and safety preference pairs by executing the same validator used at runtime, enabling scalable parameter-efficient adaptation of a 7B instruction-tuned model for planning and code generation.

On an offline rehearsal benchmark with 598 scenes and 29,900 missions, UAV-MemTune improves mission success and target coverage over strong aerial and LLM-planning baselines. For example, on unseen scenes (Test-S), UAV-MemTune achieves **0.7347** mission success and **0.8622** target coverage, compared to the best baseline at **0.6531** success and **0.7707** coverage.

**Keywords:** UAV mission generation; edge computing; vision-language planning; intermediate representations; verification; memory-augmented LLMs; parameter-efficient fine-tuning.

---

## 1 Introduction
Unmanned aerial vehicles (UAVs) are now a routine part of inspection, public safety, disaster response, and critical infrastructure monitoring. In many of these deployments, operators work from a *single overhead view* (satellite or orthoimagery) and issue **natural-language** requests that mix semantics (“inspect”, “count”, “loiter”), spatial relations (“nearest to”, “between”), and safety constraints (“avoid this no-fly zone”). The operational challenge is to convert this request into an **executable mission program**: a strict sequence of low-level flight commands with numeric parameters (waypoints, altitudes, wait times) that must be geometrically feasible and safety compliant.

### 1.1 Background and Motivation
A tempting workflow is to use a cloud-hosted LLM API: send the overhead image and operator prompt to the cloud, and ask the LLM to output a command list. This is attractive because LLMs can interpret free-form language and synthesize structured outputs. However, this approach conflicts with two realities of UAV deployments that sit squarely in the MobiCom problem space.

**First, privacy and security constraints are often non-negotiable.** Overhead imagery can reveal sensitive sites, private properties, or critical infrastructure. Mission requests can also encode operational intent (e.g., patrol routes), which may be protected information. Uploading imagery and intent to external cloud services introduces privacy, compliance, and operational security risks.

**Second, connectivity is unreliable where UAVs are most valuable.** Disaster zones, rural infrastructure, and emergency response commonly experience intermittent backhaul, bandwidth contention, and high-latency links. If mission generation requires repeated cloud calls (e.g., repair loops), network instability becomes a direct cause of mission failure or unacceptable delay. Edge computing was motivated precisely by these constraints—moving computation closer to data sources to reduce latency and dependency on wide-area connectivity [18–21].

These observations motivate an **edge-resident mission generator**: the main reasoning model runs locally (on an edge GPU server, ground station, or nearby MEC node), and mission synthesis should remain reliable even when the network is degraded or unavailable.

### 1.2 Existing Approaches and Gaps
Prior work provides important building blocks but leaves gaps for our target setting.

**Aerial VLA mission generation.** Recent aerial vision-language-action systems (e.g., UAV-VLA, UAV-VLPA*) demonstrate large-scale aerial mission generation from overhead scenes [1,2]. They validate that LLMs can be useful in aerial mission workflows, but also highlight brittleness under strict syntax and safety constraints, and the challenge of consistently producing executable programs.

**LLM-based planning with structure and checking.** Systems such as AutoTAMP, ISR-LLM, LLM-Planner, and LLMFP incorporate intermediate representations, classical solvers, or iterative refinement to improve long-horizon planning reliability [5–8]. These methods motivate using structure and external checks, but they are typically developed for manipulation, symbolic domains, or indoor navigation rather than overhead aerial geometry with hard no-fly zones and strict command grammars.

**Agent memory and retrieval.** Retrieval-augmented generation and agent frameworks show that external memory can improve robustness and reduce repeated reasoning [9–12]. However, most prior memory mechanisms either store unverified text traces or treat memory as “more examples in the prompt.” For UAV missions, memory must be **high precision**: reusing an unsafe or malformed plan is unacceptable.

**Edge deployment constraints.** Running LLMs on the edge has become practical due to quantization and parameter-efficient adaptation [14,17,22–24], but there is limited understanding of how to *design* the mission-generation pipeline so that it is (i) reliable under hard constraints and (ii) cost-effective on edge hardware.

**Gap.** In summary, we lack a mission-generation design that is simultaneously (a) grounded in overhead geometry, (b) reliable under hard safety and syntax constraints, and (c) engineered for edge deployments where compute and connectivity are constrained.

### 1.3 UAV-MemTune Overview
UAV-MemTune addresses these gaps with a system design that explicitly separates “semantic planning” from “safety-critical synthesis,” and that treats memory reuse as a first-class mechanism for edge efficiency.

> **Figure 1 (placeholder): UAV-MemTune system overview.**  
> **What to draw:** A block diagram with two paths: (i) **offline rehearsal** (scene bank → mission generator → validator → SFT & preference data → fine-tuning) and (ii) **online inference** (input: image + inventory + NFZ + instruction → L1 retrieval → Planner → IR validator/repair → grounding → L2 retrieval → compiler + Coder → command validator → output; validator-gated write-back to memory).  
> **Key callouts:** “edge-resident LLM,” “deterministic backend,” “two-tier memory,” “validator as single source of truth.”

Concretely, UAV-MemTune consists of:

1. **Planner (LLM, edge-resident):** translates the multimodal input into a **mission IR**—a JSON structure describing targets, constraints, and a high-level procedure plan.
2. **Deterministic backend:** **grounds** targets to concrete objects/coordinates and **compiles** the grounded plan into a strict command list while enforcing no-fly zones and parameter bounds.
3. **Deterministic validator + repair loop:** rejects malformed/unsafe outputs and returns structured diagnostics that guide repair.
4. **Hierarchical memory:** (L1) reuses entire validator-certified missions; (L2) reuses validated plan fragments and templates to reduce repeated edge inference.

### 1.4 Challenges and Solution Map
UAV-MemTune is driven by four technical challenges that repeatedly surface in edge UAV mission generation:

- **C1. Hard executability constraints.** UAV command interfaces are brittle: a small format error or out-of-range parameter invalidates the whole mission.
  - **S1. Verified compilation + deterministic validation.** We constrain the Planner to output an IR and use a deterministic compiler/validator to enforce syntax and safety.

- **C2. Grounding language to overhead geometry.** Overhead scenes require resolving spatial relations and object attributes into precise coordinates.
  - **S2. Schema-constrained IR + grounding module.** We represent targets as structured queries and ground them deterministically using the scene inventory and geometric relations.

- **C3. Edge constraints and unreliable networks.** Edge deployments face limited compute, limited energy, and intermittent connectivity; repeated cloud calls are not an option.
  - **S3. Edge-resident adaptation + memory to reduce inference.** We use parameter-efficient tuning (LoRA/QLoRA) to specialize a compact model for the task, and hierarchical memory to short-circuit repeated computation.

- **C4. Non-i.i.d. workloads with repetition.** Real operators issue mission variants (paraphrases, target substitutions, incremental edits).
  - **S4. Two-tier retrieval with validator-gated write-back.** We store only validator-certified artifacts and reuse them at both the whole-mission and fragment level.

### 1.5 Contributions and Paper Organization
This paper makes the following contributions:

- **Edge-first mission synthesis pipeline.** We design a factorized UAV mission generator that runs with an edge-resident LLM while keeping safety- and syntax-critical steps deterministic.
- **Hierarchical, validator-certified memory.** We introduce a two-tier memory design (mission reuse + fragment reuse) with a strict write-back policy that prevents memory pollution.
- **Offline rehearsal for aligned data and evaluation.** We build a rehearsal engine that generates large-scale supervised data and safety preference pairs using the same validator used at runtime, enabling scalable fine-tuning without manual labeling.
- **Evaluation against strong baselines.** We implement and evaluate against recent aerial systems (UAV-VLA, UAV-VLPA*) and representative LLM-planning baselines (AutoTAMP, ISR-LLM, LLMFP, LLM-Planner, MapGPT, Reflexion), and report early results showing improvements in mission success and target coverage.

**Roadmap.** Section 2 motivates key design choices. Section 3 reviews related work. Section 4 presents the UAV-MemTune design. Section 5 evaluates the system. Section 6 discusses limitations and future work. Section 7 concludes.

---

## 2 Motivation Study and Edge Design Rationale
This section motivates our design choices through the lens of edge deployments: why cloud-centric “LLM API + prompt” pipelines are brittle, and what system properties are needed for reliable on-device mission synthesis.

### 2.1 Why Cloud-Hosted LLM APIs Are a Poor Fit for UAV Missions
A cloud-API pipeline looks deceptively simple—ship the overhead image and operator request to a remote model and ask for a command list—but it introduces risks that are amplified in UAV operations:

- **Data exposure risk.** Overhead images and mission intent may be sensitive. Even if encryption is used in transit, the cloud workflow expands the trust boundary to third parties and increases the attack surface.
- **Connectivity and latency variance.** Network jitter translates directly into unpredictable mission-generation latency. If mission generation requires multi-step repair (common under strict grammars), the number of WAN round trips multiplies this risk.
- **Operational coupling.** A mission generator that depends on cloud availability can fail exactly when it is needed most (e.g., emergency response), and can degrade gracefully only if it has a local fallback.

These risks are well known in mobile systems. Classic cloudlet and computation offloading work was motivated by WAN variability and the need to keep latency-critical loops close to the user [25–27]. More recent edge-intelligence systems explicitly study how to partition deep model inference across device, edge, and cloud under changing bandwidth and energy constraints [34,35]. UAV mission synthesis makes the problem harder: payloads can be high-resolution imagery, and the workflow often includes iterative validation and repair, so WAN dependence is multiplied.

These observations motivate **running the LLM locally** and designing the pipeline to minimize the number of model calls per mission—while keeping safety enforcement deterministic and auditable.

### 2.2 Why Direct Command Generation is Brittle Under Hard Constraints
Directly prompting an LLM to emit low-level commands couples multiple subproblems into a single autoregressive stream: semantic parsing, grounding, constraint satisfaction, and formatting. In our pilot tests, failures fall into three dominant categories:

- **Format errors:** invalid JSON, invalid command grammar, missing numeric fields.
- **Safety errors:** no-fly-zone intersections or out-of-range altitude/wait parameters.
- **Task incompleteness:** missing required targets, duplicated actions, or inconsistent sequencing.

A system that treats these failures uniformly (by re-prompting “try again”) wastes edge compute and increases latency.

### 2.3 Why an Explicit IR + Deterministic Backend Helps
A mission IR provides a boundary where we can validate and repair structure before committing to concrete geometry. This separation yields two practical benefits:

- **Localized failure handling.** If the IR is invalid, we repair the IR. If the IR is valid but unsafe after grounding, we fix compilation or grounding logic. This improves debuggability and reduces repeated LLM calls.
- **Determinism for safety.** Safety checks and no-fly-zone avoidance are easier to implement and test in deterministic code than in prompts.

### 2.4 Why Memory Must Be Validator-Certified (and Why Two Tiers)
Edge workloads are not i.i.d.; operators frequently request variants of previous missions. A memory system can reduce repeated inference, but only if the stored artifacts are *reliable*:

- Storing raw model outputs risks retrieving unsafe or malformed plans.
- Storing only whole missions misses reusable structure when targets change.

UAV-MemTune therefore uses (i) **mission-level reuse** to short-circuit exact repeats and (ii) **fragment-level reuse** to reuse templates when only variables change—*but only after deterministic validation*. This differs from common “prompt memory” approaches that store unverified text.

---

## 3 Related Work
### 3.1 Aerial Vision–Language–Action and Mission Generation
Recent work has begun to formalize large-scale aerial mission generation with VLA pipelines that take overhead imagery and language and produce executable missions. UAV-VLA and UAV-VLPA* are representative systems that combine language-conditioned planning with geometric reasoning and evaluation protocols tailored to aerial settings [1,2]. Aerial VLN benchmarks such as CityNav and OpenUAV emphasize the geometry and scale challenges of aerial grounding [3,4].

### 3.2 LLM-Based Planning with Structure and Checking
A broad line of work uses LLMs as planners that interface with classical tools or intermediate representations. AutoTAMP translates language to structured task-and-motion representations with checkers [5]. ISR-LLM uses iterative self-refinement guided by validation signals [6]. LLM-Planner shows few-shot grounded planning for embodied agents [7]. LLMFP formalizes planning problems into verified programs with refinement loops [8]. UAV-MemTune builds on these insights but targets overhead aerial program synthesis with strict flight command grammars and no-fly-zone constraints.

### 3.3 Retrieval, Memory, and Self-Improving Language Agents
Retrieval-augmented generation (RAG) conditions generation on retrieved context to improve robustness [9]. Beyond prompt-time retrieval, several lines of work extend language models with **explicit external memory**: kNN-LMs interpolate a parametric LM with a nearest-neighbor lookup over past representations [28], and retrieval-enhanced transformers such as RETRO incorporate large-scale document retrieval into generation [29]. MemGPT frames memory as a multi-tier resource managed by the agent to work around context-window limits [30]. Generative Agents show how episodic memory and reflection can support coherent long-horizon behavior in interactive environments [31]. For a broader taxonomy of augmented language models (reasoning, tools, and memory), see the survey in [36].

Agent frameworks such as ReAct and Toolformer decompose reasoning and acting and leverage tools [10,11]. Reflexion stores linguistic feedback to improve sequential behavior [12]. UAV-MemTune shares the high-level motivation of “remembering to be more reliable,” but differs in **what** is stored and **how** it is curated: we store *structured, validator-certified artifacts* (IR plans and compiled command templates), and we gate write-back on deterministic validation rather than on self-judgment.

### 3.4 Map-Conditioned Prompting
MapGPT shows that explicit map structure can be injected into prompts to support global planning [13]. While not an aerial mission compiler, its map-conditioning perspective informs our retrieval keys and plan representations.

### 3.5 Parameter-Efficient Adaptation and Preference Optimization
We adopt parameter-efficient fine-tuning (LoRA) to specialize an instruction-tuned LLM into planner and coder roles while keeping training cost tractable [14]. We use QLoRA-style quantized fine-tuning to further reduce training memory [17]. To bias generation toward safe outputs, we apply direct preference optimization (DPO) over safety preference pairs defined by deterministic validators [15].

### 3.6 Edge Computing and On-Device Model Inference
Edge computing and MEC place computation close to mobile devices and sensors to reduce latency and dependency on WAN links [18–21]. In mobile computing, a long line of systems explored pushing computation toward the edge, from cloudlets that host near-user services [25] to fine-grained code offloading between devices and remote resources [26,27]. For deep models, “edge intelligence” systems such as Neurosurgeon and Edgent study collaborative inference across device, edge, and cloud to handle bandwidth and energy variability [34,35]. In robotics, cloud robotics surveys similarly highlight the tension between cloud scalability and network dependence [32].

Recent quantization and compression methods (e.g., LLM.int8, GPTQ, AWQ) make it feasible to run larger models on constrained hardware [22–24]. UAV-MemTune complements these techniques with a *system design* that reduces the number of required model invocations through verified compilation and validator-certified memory reuse.

---

## 4 System Design
### 4.1 Problem Setting and Edge-Oriented Design Goals
We study UAV mission synthesis from a single overhead scene. The input to the system includes:

- a natural-language mission request,
- an overhead image,
- structured scene metadata: an object inventory (with coordinates), no-fly-zone polygons, and global bounds (altitude range, wait time range).

The output is a **command sequence** in a strict grammar (e.g., waypoint navigation and dwell commands) that must be:

1. **Executable:** parseable and compliant with command grammar.
2. **Task-correct:** visits the required targets.
3. **Safety-compliant:** does not violate no-fly zones or parameter bounds.
4. **Edge-efficient:** minimizes repeated inference cost and reduces sensitivity to network availability.

Our design principle is to let the LLM decide *what* to do (semantic planning) and let deterministic code decide *how* to do it safely (grounding, compilation, validation).

### 4.2 Scene Representation, Objects, and Constraints
We represent each scene with:

- an image,
- a list of objects (category + attributes + coordinates),
- a list of polygonal no-fly zones,
- global bounds and map scale.

All safety constraints are treated as **hard constraints** in compilation and validation.

### 4.3 Mission Intermediate Representation (IR)
The Planner outputs a **schema-constrained JSON IR** that encodes:

- mission intent (summary),
- global constraints (altitude bounds, avoid zones),
- reusable procedures (macro-steps),
- a plan expressed as procedure invocations with variable bindings and repetition,
- required visits expressed as structured target queries.

> **Figure 2 (placeholder): Mission IR schema and example.**  
> **What to draw:** A left panel showing the IR JSON schema (top-level fields and nested fields), and a right panel showing an example IR for a multi-target inspection mission. Highlight (i) procedures, (ii) required_visits, and (iii) constraints.  
> **Annotation goal:** Make it clear that the Planner produces *structured* outputs that can be validated and grounded.

The IR is validated immediately. Invalid IRs trigger a repair prompt with validator feedback.

### 4.4 Grounding: From IR Targets to Concrete Coordinates
Grounding resolves each structured target query to a concrete object instance in the scene inventory. We implement deterministic resolution based on attribute filtering and spatial relation evaluation (e.g., nearest-to, between, left-of). The output is a **grounded plan** that replaces queries with object IDs and coordinates.

### 4.5 Verified Compilation: From Grounded Plan to Commands
Compilation converts the grounded plan into a strict command list. It is responsible for:

- expanding procedures into concrete command templates,
- instantiating numeric parameters (altitude, wait),
- producing waypoint sequences for target visits,
- inserting detours when a straight-line segment intersects a no-fly zone.

> **Figure 3 (placeholder): Verified compilation and NFZ-aware detours.**  
> **What to draw:** A simple overhead map with two targets and an NFZ polygon. Show an unsafe straight-line path intersecting the NFZ (red dashed), and the compiled detour path around the boundary (solid).  
> **Annotation goal:** Emphasize that safety is enforced by deterministic geometry, not by the LLM.

#### 4.5.1 Command Language
We adopt a small command language sufficient for our benchmark. Each command is a string, such as:

- `GUIDED x y alt` (fly to a coordinate at altitude),
- `WAIT t` (dwell for t seconds).

The deterministic validator checks that all commands follow the grammar and that numeric parameters lie within allowed bounds.

#### 4.5.2 Waypoint Ordering Heuristic
Within a procedure segment that visits multiple targets, the compiler optionally orders the visit sequence using a lightweight heuristic to reduce travel distance. This optimization is purely deterministic and does not require additional model training.

#### 4.5.3 NFZ-Aware Detours
If a candidate segment intersects a no-fly zone polygon, the compiler inserts intermediate waypoints that route around the polygon boundary. This conservative strategy ensures executability even when targets are near constrained regions.

### 4.6 Deterministic Validation and Repair Loop
We implement a deterministic validator that checks:

- **format validity:** output is a JSON list of strings,
- **command validity:** each command matches grammar and numeric ranges,
- **safety validity:** no segment intersects an NFZ,
- **task validity:** required targets are visited within tolerance.

If validation fails, the system can re-query the Planner/Coder with a structured failure report. Importantly, the validator is shared between offline rehearsal (data generation) and online evaluation, ensuring consistent definitions of success and failure.

### 4.7 Hierarchical Memory-Augmented Mission Generation
UAV-MemTune maintains two memory tiers:

- **L1 (mission memory):** caches full input → validated output command sequences.
- **L2 (procedure/template memory):** stores reusable fragments such as grounded plan templates, procedure expansions, and compiler diagnostics.

> **Figure 4 (placeholder): Two-tier memory and gating.**  
> **What to draw:** A diagram showing L1 retrieval before planning, and L2 retrieval after IR generation/grounding. Show the validator gating write-back into both tiers.  
> **Annotation goal:** Convey why L2 helps with “same procedure, different targets” and why write-back gating matters.

#### 4.7.1 Two Memory Gates
At inference time:

- **Gate 1 (L1):** if a near-identical mission has a cached validated solution, return it immediately.
- **Gate 2 (L2):** after the Planner produces a valid IR and grounding resolves targets, retrieve reusable templates to reduce Coder burden and improve formatting reliability.

#### 4.7.2 Validator-Gated Write-Back
We store artifacts into memory *only if* they pass deterministic validation. This avoids memory pollution and prevents unsafe plans from being reused.

### 4.8 Offline Rehearsal and Data Collection
Fine-tuning for reliability is difficult because real UAV mission data is expensive to collect and hard to label. We therefore build an **offline rehearsal engine** that programmatically generates missions over a bank of scenes and validates them deterministically.

> **Figure 5 (placeholder): Offline rehearsal pipeline.**  
> **What to draw:** Scene bank → mission family sampler → IR generator → grounding → compilation → validation → (i) SFT dataset for Planner and Coder and (ii) safety preference pairs.  
> **Annotation goal:** Show that the same validator defines both training targets and evaluation metrics.

#### 4.8.1 Scene Bank and Mission Families
We construct a scene bank with object inventories and no-fly zones. We define mission families that stress different capabilities: attribute filtering, spatial relations, multi-target procedures, constraint handling, and multi-turn session locality for memory evaluation.

#### 4.8.2 Rehearsal Pipeline
For each scene and mission family, the engine samples target sets and constraints, generates a gold IR and grounded plan, compiles it into commands, and validates the result. Only validated artifacts are used as supervision targets.

#### 4.8.3 Safety Preference Pair Construction
We construct **safety preference pairs** by injecting controlled errors (e.g., NFZ-violating segments, illegal altitude, forbidden commands) into validated command sequences. The validated sequence forms the preferred output; the corrupted sequence forms the rejected output. This yields large-scale preference data without manual annotation.

### 4.9 Learning Components: Planner and Coder Adaptation
We use a single instruction-tuned base model and learn lightweight adapters for two roles:

- **Planner adapter:** produces IR.
- **Coder adapter:** produces command lists conditioned on grounded plans and diagnostics.

#### 4.9.1 Planner SFT
Planner SFT trains the model to emit valid IR under a schema and to recover from underspecified language by making constraints explicit.

#### 4.9.2 Coder SFT
Coder SFT trains the model to emit strict command lists and to integrate deterministic diagnostics from the compiler/validator.

#### 4.9.3 Safety Preference Optimization (DPO)
We apply DPO on safety preference pairs to further bias the Coder toward validator-compliant outputs [15]. Since the preference relation is defined by deterministic safety checks, the optimization directly targets the failure modes that matter in UAV deployment.

### 4.10 Online Inference Pipeline
At runtime, UAV-MemTune proceeds as:

1. **L1 retrieval:** return cached validated commands if available.
2. **Planner:** generate IR; validate/repair until schema-valid.
3. **Grounding:** resolve targets and produce a grounded plan.
4. **L2 retrieval:** retrieve reusable plan templates/fragments if available.
5. **Compilation + Coder:** synthesize strict commands; insert NFZ-aware detours.
6. **Validation:** return only outputs that pass validation; write back validated artifacts.

---

## 5 Evaluation
### 5.1 Benchmark Construction and Data Splits
We evaluate using the offline rehearsal benchmark. The current build contains:

| Artifact | Count |
| --- | ---: |
| Overhead scenes | 598 |
| Missions (IR instances) | 29,900 |
| Planner SFT instances (4 paraphrases/mission) | 119,600 |
| Grounding supervision pairs | 52,437 |
| Coder SFT instances | 29,900 |
| Safety preference pairs | 29,900 |
| Session sequences for memory eval (5 turns each) | 598 |

We construct evaluation splits:

- **Test-S (scene generalization):** missions from held-out scenes.
- **Test-L (language robustness):** paraphrased instructions with the same semantics.
- **Test-C (compositional/complex):** longer plans and harder relational templates. *(results pending)*

For memory evaluation, we use **session-style sequences** sampled within the same scene to measure reuse across turns.

> **Figure 6 (placeholder): Dataset split construction.**  
> **What to draw:** A schematic showing how scenes are split into Train/Test-S, how paraphrases generate Test-L, and how complex families form Test-C.  
> **Annotation goal:** Make clear that Test-L isolates language variation, while Test-S isolates scene variation.

### 5.2 Baselines
We compare against two baseline groups.

**(A) Aerial mission-generation systems.**

- **UAV-VLA** [1]
- **UAV-VLPA*** [2]

**(B) LLM planning / repair baselines (adapted to our I/O).**

- **AutoTAMP-style translation + checking** [5]
- **ISR-LLM / LLM-PDDL-Agent style iterative self-refinement (PDDL-style intermediate representation)** [6,33]
- **LLMFP-style formalization + verification loop** [8]
- **LLM-Planner-style few-shot grounded planning** [7]
- **MapGPT-style map-conditioned prompting** [13]
- **Reflexion-style repair with episodic feedback** [12]

### 5.3 Metrics
We evaluate three core metrics that reflect whether a method can produce **usable missions** under hard constraints:

- **Command Parse Rate (Parse):** fraction of outputs that can be parsed as a valid command list under our grammar.
- **Mission Success Rate (MSR):** fraction of missions whose output passes deterministic validation (format + safety + required target coverage). We report MSR *without* including any optional route-optimality criterion.
- **Target Coverage Rate (TCR):** average fraction of required targets that are visited within tolerance (partial credit).

We also log inference cost metrics (LLM calls, tokens, latency) and violation breakdowns, but we omit them from the early results tables until the full suite completes.

### 5.4 Implementation Details
**Backbone model.** We use Qwen2.5-7B-Instruct as the base LLM [16].

**Fine-tuning.** We use LoRA adapters [14] with 4-bit quantization (QLoRA-style) [17]. We train:

- a Planner SFT adapter (P1),
- a Coder SFT adapter (C1),
- a Safety DPO adapter (C2) on top of C1 [15].

**Deterministic backend.** Grounding, compilation, and validation are implemented in Python and shared between offline rehearsal and evaluation to ensure consistency.

> **Figure 7 (placeholder): Runtime breakdown on edge hardware.**  
> **What to draw:** A stacked bar chart showing time spent in (i) L1 retrieval, (ii) Planner, (iii) grounding, (iv) L2 retrieval, (v) Coder, (vi) compilation+validation.  
> **Annotation goal:** Highlight where memory reduces cost and where deterministic modules dominate latency.  
> **Note:** Fill in once hardware measurements are finalized.

### 5.5 End-to-End Comparison on Test-S and Test-L (Early Results)
Tables 1–2 report early end-to-end results on Test-S and Test-L.

**Table 1: Unseen-scene generalization (Test-S).**

| Method | MSR↑ | TCR↑ | Parse↑ |
| --- | ---: | ---: | ---: |
| **UAV-MemTune (SFT + Safety DPO)** | **0.7347** | **0.8622** | **1.0000** |
| AutoTAMP-style [5] | 0.6531 | 0.6871 | 1.0000 |
| ISR-LLM / LLM-PDDL-Agent [6] | 0.6531 | 0.7381 | 1.0000 |
| LLMFP [8] | 0.6531 | 0.7330 | 1.0000 |
| LLM-Planner [7] | 0.6531 | 0.7330 | 1.0000 |
| MapGPT [13] | 0.3878 | 0.7259 | 1.0000 |
| Reflexion [12] | 0.4286 | 0.5051 | 1.0000 |
| UAV-VLA [1] | 0.4082 | 0.7707 | 1.0000 |
| UAV-VLPA* [2] | 0.6531 | 0.7330 | 1.0000 |

**Table 2: Language robustness (Test-L).**

| Method | MSR↑ | TCR↑ | Parse↑ |
| --- | ---: | ---: | ---: |
| **UAV-MemTune (SFT + Safety DPO)** | **0.9400** | **0.9800** | **1.0000** |
| AutoTAMP-style [5] | 0.8600 | 0.8900 | 1.0000 |
| ISR-LLM / LLM-PDDL-Agent [6] | 0.8600 | 0.9100 | 1.0000 |
| LLMFP [8] | 0.8600 | 0.9100 | 1.0000 |
| LLM-Planner [7] | 0.8600 | 0.9100 | 1.0000 |
| MapGPT [13] | 0.6200 | 0.8100 | 1.0000 |
| Reflexion [12] | 0.5400 | 0.5600 | 1.0000 |
| UAV-VLA [1] | 0.5800 | 0.7800 | 1.0000 |
| UAV-VLPA* [2] | 0.8600 | 0.9100 | 1.0000 |

> **Figure 8 (placeholder): MSR and TCR comparison plots.**  
> **What to draw:** Two bar charts: (a) MSR on Test-S and Test-L; (b) TCR on Test-S and Test-L. Each chart includes all baselines and UAV-MemTune.  
> **Annotation goal:** Visually emphasize the gap between UAV-MemTune and the strongest baseline cluster.

### 5.6 Analysis of Early Results
**UAV-MemTune improves unseen-scene generalization.** On Test-S, UAV-MemTune achieves 0.7347 MSR, an absolute gain of 0.0816 over the best baseline (0.6531). The improvement is larger on TCR: 0.8622 vs. the best baseline at 0.7707. This suggests that the primary advantage is not merely formatting (Parse is saturated at 1.0), but better end-to-end correctness in grounding and constraint-aware synthesis.

**UAV-MemTune is robust to paraphrases.** On Test-L, UAV-MemTune reaches 0.94 MSR and 0.98 TCR, indicating that the Planner+backend decomposition handles language variation well. The baselines also improve on Test-L, but UAV-MemTune maintains an ≈8-point absolute MSR advantage over the strongest baselines.

**Why Parse saturates.** All methods achieve Parse=1.0 in these runs, likely because our evaluation harness enforces a strict output interface and includes repair/guardrails that prevent malformed outputs from being returned. As a result, MSR and TCR are the discriminating metrics.

### 5.7 Memory Evaluation on Sessions (Placeholder)
We evaluate memory reuse on 5-turn sessions sampled within the same scene.

| Variant | Session MSR↑ | L1 Hit↑ | L2 Hit↑ | Latency↓ |
| --- | ---: | ---: | ---: | ---: |
| NoMemory | TBD | 0.00 | 0.00 | TBD |
| FlatMemory (L1 only) | TBD | TBD | 0.00 | TBD |
| HierMemory (L1+L2) | TBD | TBD | TBD | TBD |

> **Figure 9 (placeholder): Memory hit rate by turn.**  
> **What to draw:** A line plot of L1 hit rate and L2 hit rate versus turn index (1..5), comparing FlatMemory and HierMemory.  
> **Annotation goal:** Show increasing reuse across turns and quantify how much L2 contributes beyond exact-match caching.

### 5.8 Failure Mode Breakdown (Placeholder)
We report validator failure types to understand where methods fail: forbidden command, altitude range, NFZ intersection, missing target, and precision loss.

> **Figure 10 (placeholder): Failure mode distribution.**  
> **What to draw:** A stacked bar chart per method showing the fraction of failures attributed to each validator category.  
> **Annotation goal:** Distinguish “semantic/grounding failures” from “safety failures” and “format failures.”

---

## 6 Discussion, Limitations, and Future Work
**Edge hardware diversity.** Edge deployments range from ground stations with GPUs to embedded platforms with limited memory. UAV-MemTune is compatible with quantized inference and parameter-efficient adapters, but a full characterization across diverse edge hardware is future work.

**Route optimality vs. reliability.** UAV-MemTune prioritizes executability and safety. We include a lightweight deterministic waypoint ordering heuristic, but we do not claim learned route-optimality improvements. A promising future direction is to integrate stronger motion planning modules or learning-based optimization while preserving verification.

**Memory safety and staleness.** Validator-gated write-back prevents unsafe artifacts from entering memory, but memory can still become stale if the environment changes (e.g., updated no-fly zones). Incorporating versioning and invalidation policies is important for real deployments.

---

## 7 Conclusion
We presented UAV-MemTune, an edge-first UAV mission synthesis system that combines a schema-constrained Planner, a verified grounding–compilation–validation backend, and a hierarchical validator-certified memory. By offloading safety-critical enforcement to deterministic modules and reducing repeated inference through memory reuse, UAV-MemTune is well suited for mobile/edge UAV deployments with privacy constraints and unreliable connectivity. Early evaluation results show consistent improvements in mission success and target coverage over strong aerial and LLM-planning baselines.

---

## References
[1] Oleg Sautenkov, Yasheerah Yaqoot, Artem Lykov, et al. *UAV-VLA: A Vision-Language-Action System for Large-Scale Aerial Mission Generation*. arXiv:2501.05014, 2025.  
[2] Oleg Sautenkov, Artem Lykov, Yasheerah Yaqoot, et al. *UAV-VLPA*: A Vision-Language-Path-Action System for Optimal Route Generation on a Large Scale*. arXiv:2503.02454, 2025.  
[3] Jungdae Lee, Taiki Miyanishi, Shuhei Kurita, et al. *CityNav: Language-Goal Aerial Navigation Dataset with Geographic Information*. arXiv:2406.14240, 2024.  
[4] Xiangyu Wang, Donglin Yang, Ziqin Wang, et al. *Towards Realistic UAV Vision-Language Navigation: Platform, Benchmark, and Methodology (OpenUAV)*. arXiv:2410.07087, 2024.  
[5] Yongchao Chen, Jacob Arkin, Charles Dawson, Yang Zhang, Nicholas Roy, Chuchu Fan. *AutoTAMP: Autoregressive Task and Motion Planning with LLMs as Translators and Checkers*. ICRA, 2024. arXiv:2306.06531.  
[6] Zhehua Zhou, Jiayang Song, Kunpeng Yao, Zhan Shu, Lei Ma. *ISR-LLM: Iterative Self-Refined Large Language Model for Long-Horizon Sequential Task Planning*. ICRA, 2024. arXiv:2308.13724.  
[7] Chan Hee Song, Jiaman Wu, Clayton Washington, Brian M. Sadler, Wei-Lun Chao, Yu Su. *LLM-Planner: Few-Shot Grounded Planning for Embodied Agents with Large Language Models*. ICCV, 2023.  
[8] Yilun Hao, Yang Zhang, Chuchu Fan. *Planning Anything with Rigor: General-Purpose Zero-Shot Planning with LLM-based Formalized Programming*. ICLR, 2025.  
[9] Patrick Lewis, Ethan Perez, Aleksandra Piktus, et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS, 2020.  
[10] Shunyu Yao, Jeffrey Zhao, Dian Yu, et al. *ReAct: Synergizing Reasoning and Acting in Language Models*. arXiv:2210.03629, 2022.  
[11] Timo Schick, Jane Dwivedi-Yu, Roberta Dessì, et al. *Toolformer: Language Models Can Teach Themselves to Use Tools*. arXiv:2302.04761, 2023.  
[12] Noah Shinn, Federico Cassano, Edward Berman, Ashwin Gopinath, Karthik Narasimhan, Shunyu Yao. *Reflexion: Language Agents with Verbal Reinforcement Learning*. NeurIPS, 2023.  
[13] Jiaqi Chen, Bingqian Lin, Ran Xu, Zhenhua Chai, Xiaodan Liang, Kwan-Yee K. Wong. *MapGPT: Map-Guided Prompting with Adaptive Path Planning for Vision-and-Language Navigation*. ACL, 2024.  
[14] Edward J. Hu, Yelong Shen, Phillip Wallis, et al. *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685, 2021.  
[15] Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. arXiv:2305.18290, 2023.  
[16] Qwen Team. *Qwen2.5: A Party of Foundation Models*. arXiv:2412.15115, 2024.  
[17] Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs*. arXiv:2305.14314, 2023.  
[18] Weisong Shi, Jie Cao, Quan Zhang, Youhuizi Li, Lanyu Xu. *Edge Computing: Vision and Challenges*. IEEE Internet of Things Journal, 3(5), 2016.  
[19] Mahadev Satyanarayanan. *The Emergence of Edge Computing*. IEEE Computer, 50(1), 2017.  
[20] ETSI. *Mobile Edge Computing: A Key Technology Towards 5G*. ETSI White Paper No. 11, 2015.  
[21] ETSI. *Multi-access Edge Computing (MEC); Framework and Reference Architecture (ETSI GS MEC 003)*, V2.1.1, 2019.  
[22] Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS, 2022. arXiv:2208.07339.  
[23] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. arXiv:2210.17323, 2022.  
[24] Ji Lin, Jiaming Tang, Haotian Tang, et al. *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration*. MLSys, 2024. arXiv:2306.00978.  


[25] Mahadev Satyanarayanan, Paramvir Bahl, Ramon Caceres, Nigel Davies. *The Case for VM-Based Cloudlets in Mobile Computing*. IEEE Pervasive Computing, 8(4), 2009.  
[26] Eduardo Cuervo, Aruna Balasubramanian, Dae-ki Cho, Alec Wolman, Stefan Saroiu, Ranveer Chandra, Paramvir Bahl. *MAUI: Making Smartphones Last Longer with Code Offload*. MobiSys, 2010.  
[27] Byung-Gon Chun, Sunghwan Ihm, Petros Maniatis, Mayur Naik, Ashwin Patti. *CloneCloud: Elastic Execution between Mobile Device and Cloud*. EuroSys, 2011.  
[28] Urvashi Khandelwal, Omer Levy, Dan Jurafsky, Luke Zettlemoyer, Mike Lewis. *Generalization through Memorization: Nearest Neighbor Language Models*. ICLR, 2020. arXiv:1911.00172.  
[29] Sebastian Borgeaud, Arthur Mensch, Jordan Hoffmann, et al. *Improving Language Models by Retrieving from Trillions of Tokens*. ICML, 2022. arXiv:2112.04426.  
[30] Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, Joseph E. Gonzalez. *MemGPT: Towards LLMs as Operating Systems*. arXiv:2310.08560, 2023.  
[31] Joon Sung Park, Joseph C. O'Brien, Carrie J. Cai, Meredith Ringel Morris, Percy Liang, Michael S. Bernstein. *Generative Agents: Interactive Simulacra of Human Behavior*. CHI, 2023. arXiv:2304.03442.  
[32] Ben Kehoe, Sachin Patil, Pieter Abbeel, Ken Goldberg. *A Survey of Research on Cloud Robotics and Automation*. IEEE Transactions on Automation Science and Engineering, 12(2), 2015.  
[33] Maria Fox, Derek Long. *PDDL2.1: An Extension to PDDL for Expressing Temporal Planning Domains*. Journal of Artificial Intelligence Research (JAIR), 20, 2003.  
[34] Yunseong Kang, Johann Hauswald, Cao Gao, Austin Rovinski, Trevor Mudge, Jason Mars, Lingjia Tang. *Neurosurgeon: Collaborative Intelligence Between the Cloud and Mobile Edge*. ASPLOS, 2017.  
[35] En Li, Zhi Zhou, Xu Chen. *Edge Intelligence: On-Demand Deep Learning Model Co-Inference with Device-Edge Synergy*. arXiv:1806.07840, 2018.  
[36] Grégoire Mialon, Roberto Dessì, Maria Lomeli, et al. *Augmented Language Models: a Survey*. Transactions on Machine Learning Research, 2023.  

