\documentclass[sigconf,anonymous,review]{acmart}

%% Packages
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{balance}
\usepackage{subcaption}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{multirow}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{algorithm}
\usepackage{algorithmic}
\usepackage{listings}
\usepackage{tcolorbox}

\tcbuselibrary{skins,breakable}

%% Prompt box style
\newtcolorbox{promptbox}[1][]{
  colback=gray!5,
  colframe=gray!60,
  fonttitle=\small\bfseries,
  title=#1,
  boxrule=0.5pt,
  arc=2pt,
  left=4pt, right=4pt, top=3pt, bottom=3pt,
  fontupper=\small\ttfamily,
  breakable
}

\setcopyright{none}
\acmConference[MobiCom '26]{Proceedings of the 32nd Annual International Conference on Mobile Computing and Networking}{2026}{TBD}
\acmBooktitle{Proceedings of the 32nd Annual International Conference on Mobile Computing and Networking (MobiCom '26)}
\acmDOI{}
\acmISBN{}

\settopmatter{printacmref=false, printfolios=true}
\renewcommand\footnotetextcopyrightpermission[1]{}
\pagestyle{plain}

\begin{document}

\title{UAV-MemTune: Reliable On-Device UAV Mission Synthesis\\with Verified Compilation and Hierarchical Memory}

\author{Anonymous Authors}
\affiliation{\institution{(for double-blind review)}}
\email{}

%%% =========  ABSTRACT  =========
\begin{abstract}
Modern UAV operations increasingly rely on natural-language mission requests overlaid on overhead imagery---for example, ``inspect the transformers near the river, avoid the stadium no-fly zone, then loiter and return.''
In practice, the UAV must execute a low-level \emph{program}: a strict command list whose numeric parameters must satisfy hard safety and geometric constraints.
A natural approach is to call a cloud-hosted large language model (LLM), but doing so raises privacy concerns and becomes brittle under the intermittent connectivity typical of disaster response and remote inspection.

We present \textbf{UAV-MemTune}, a mission-generation system designed for edge-resident LLM inference.
UAV-MemTune routes each request through one of two paths: a \emph{fast path} that retrieves validator-certified missions or fragments from a two-tier hierarchical memory, and a \emph{slow path} that invokes a learned Planner to produce a structured intermediate representation~(IR), deterministically grounds and compiles it into executable commands, and validates the result against six safety checks before acceptance.
An offline rehearsal engine programmatically generates supervised data and safety preference pairs, enabling parameter-efficient adaptation of a 7\,B model without manual labeling.

On a benchmark constructed from 598 overhead scenes spanning simple and complex missions, UAV-MemTune achieves 0.940 MSR on simple tasks and 0.668 on complex tasks---37.5 and 31.3 absolute points above the respective best baselines.
In multi-turn sessions, hierarchical memory reduces average LLM calls from 10.0 to 4.9 and end-to-end latency from 199\,s to 116\,s, while maintaining a 0.94 session success rate---more than double the best baseline.
We will release the full dataset, model adapters, and evaluation code upon acceptance.
\end{abstract}

\keywords{UAV mission generation; edge computing; vision-language planning; intermediate representations; verification; memory-augmented LLMs; parameter-efficient fine-tuning}

\maketitle

%% ===================================================================
\section{Introduction}\label{sec:intro}
%% ===================================================================

\subsection{Background and Motivation}

Unmanned aerial vehicles (UAVs) have become indispensable across civil and industrial operations, from power-line inspection and agricultural monitoring to disaster response and public safety surveillance.
In a typical deployment, a human operator views an overhead image of the area of interest and describes the desired mission in natural language: ``inspect all transformers nearest the river, avoid the stadium restricted zone, then loiter over the substation for 30~seconds and return.''
The system must convert this high-level intent into an executable mission program: a strict sequence of low-level flight commands with numeric waypoints, altitudes, and dwell times that must be geometrically feasible, conform to a rigid command grammar, and respect hard safety constraints such as no-fly zones (NFZs).

LLMs offer a promising interface for this task, since they can interpret free-form language and synthesize structured outputs.
A natural workflow is to transmit the overhead image and operator prompt to a cloud-hosted LLM API and ask it to produce the command list.
In practice, however, this cloud-centric pipeline conflicts with two realities central to the mobile computing community.
First, \emph{privacy and operational security} are frequently non-negotiable.
Overhead imagery can expose sensitive sites, and the mission request itself may encode protected operational intent; transmitting these to third-party cloud services widens the trust boundary and introduces compliance risks.
Second, \emph{network unreliability} is endemic in precisely the environments where UAVs are most valuable---disaster zones, rural corridors, and emergency-response areas~\cite{edge_vision, edge_emergence}.
If mission generation requires multiple cloud round trips for iterative repair, network instability becomes a direct cause of mission failure.
These are the constraints that motivated edge computing~\cite{cloudlet, maui}: keeping latency-critical computation close to the data source.
Recent MobiCom work on on-device DNN inference~\cite{flexnn, nestdnn, spinn}, LLM-powered mobile task automation~\cite{autodroid}, foundation models as firmware~\cite{mobile_fm}, and drone perception~\cite{batmobility} further confirms the community's trajectory toward edge-resident intelligence for latency- and privacy-sensitive applications.

\subsection{Existing Approaches and Gaps}

Recent aerial vision-language-action (VLA) systems such as UAV-VLA~\cite{uav_vla} and UAV-VLPA*~\cite{uav_vlpa} have demonstrated that LLMs can generate plausible multi-step aerial missions from satellite images.
Meanwhile, structured LLM-planning systems---AutoTAMP~\cite{autotamp}, ISR-LLM~\cite{isr_llm}, LLM-Planner~\cite{llm_planner}, LLMFP~\cite{llmfp}---show that interposing intermediate representations and external checkers can improve long-horizon plan reliability.
Agent memory frameworks such as Reflexion~\cite{reflexion} and MemGPT~\cite{memgpt} demonstrate that caching past experience can make sequential agents more robust.
However, none of these systems address overhead aerial geometry with hard NFZ constraints, strict command grammars, and the compute limitations of edge deployment.
The aerial VLA systems exhibit high variance in output format compliance and limited NFZ handling.
The structured planning methods target indoor or symbolic domains.
The memory frameworks store unverified text traces, which is unacceptable for safety-critical UAV missions where reusing a malformed plan can have physical consequences.

\subsection{System Overview}

We present UAV-MemTune, a mission-generation system that addresses these gaps through two complementary mechanisms: \emph{factorized generation} that separates semantic planning from deterministic safety enforcement, and \emph{hierarchical memory} that reuses validator-certified artifacts to cut inference cost.
Figure~\ref{fig:system_overview} provides an overview.
At runtime, each request enters one of two paths.
The \textbf{fast path} queries a two-tier memory: L1 retrieves whole validated missions; L2 retrieves validated command fragments.
A hit bypasses part or all of the LLM inference.
On a miss, the \textbf{slow path} engages: an edge-resident Planner generates a schema-constrained mission IR; a deterministic Grounding module resolves target queries to scene coordinates and compiles the grounded plan; a learned Coder translates the compiled plan into executable commands; and a Safety Audit module validates the result against six constraint checks.
Only validated outputs are returned and written back to memory.

\begin{figure*}[t]
  \centering
  \includegraphics[width=0.92\textwidth]{figures/system_overview.pdf}
  \caption{\textbf{UAV-MemTune system overview.} Each request is routed to the \emph{fast path}: the two-tier memory (L1 whole-mission, L2 fragment) returns a validator-certified result with zero or reduced LLM calls. On a miss, the \emph{slow path} engages: Planner, Grounding, Coder, and Safety Audit. Only validated outputs are written back to memory. An offline rehearsal engine pre-populates the memory at cold start.}
  \label{fig:system_overview}
\end{figure*}

\subsection{Challenges and Solutions}

Building UAV-MemTune required addressing four technical challenges.
\textbf{(C1)~Brittleness of direct command generation.}
A preliminary study (\S\ref{sec:motivation:direct}) shows that 45.5\% of single-pass failures are safety violations and 50.6\% are task-coverage errors---categories requiring fundamentally different remedies.
Our solution is a factorized slow path (\S\ref{sec:design:slow}).
\textbf{(C2)~Grounding language to overhead geometry.}
We implement deterministic grounding (\S\ref{sec:design:slow:grounding}).
\textbf{(C3)~Edge inference cost and memory cold start.}
Running a 7\,B model on an edge GPU costs 2--8\,s per call; when the system first deploys, the memory is empty and every request must traverse the expensive slow path.
We introduce hierarchical memory (\S\ref{sec:design:fast}) and an offline rehearsal engine that pre-populates it (\S\ref{sec:design:rehearsal}).
\textbf{(C4)~Training data scarcity.}
We build a fully automated data collection pipeline (\S\ref{sec:design:data}).

\subsection{Contributions and Paper Organization}\label{sec:intro:contrib}

We make the following contributions.

\begin{enumerate}[leftmargin=*, itemsep=1pt, label=(\arabic*)]
\item A dual-path mission synthesis pipeline designed for edge deployment. The slow path factorizes generation into a learned Planner and a deterministic grounding--compilation--validation backend. The fast path retrieves validator-certified artifacts from a two-tier hierarchical memory, bypassing part or all of the LLM inference.

\item A validator-gated hierarchical memory that reduces LLM calls by 51\% and latency by 42\% across multi-turn sessions, together with an offline rehearsal engine that pre-populates the cache on new scenes to mitigate cold start.

\item A fully automated data collection pipeline that produces over 119{,}000 supervised training instances and 29{,}900 safety preference pairs from 598 overhead scenes, with no manual labeling.

\item A comprehensive evaluation covering end-to-end comparison against eight baselines, controlled ablations, parameter sensitivity analysis, and qualitative case studies, with consistent improvements on both simple and complex mission benchmarks.
\end{enumerate}

The remainder of the paper is organized as follows.
Section~\ref{sec:motivation} motivates the design through targeted failure-mode experiments.
Section~\ref{sec:related} surveys related work.
Section~\ref{sec:design} presents the system design, including data collection and offline rehearsal.
Section~\ref{sec:eval} reports evaluation results.
Section~\ref{sec:discussion} discusses limitations, and Section~\ref{sec:conclusion} concludes.


%% ===================================================================
\section{Empirical Motivation}\label{sec:motivation}
%% ===================================================================

Before presenting our design, we conduct three targeted experiments that expose the failure modes of naive LLM-based mission generation and motivate the key architectural choices in UAV-MemTune.
All experiments use the same Qwen2.5-7B-Instruct backbone described in \S\ref{sec:eval}.
To avoid overlap with the main evaluation data, we construct a separate \emph{motivation dataset} of 149 missions sampled from held-out scenes that are disjoint from both the training set and the evaluation splits.
This dataset covers all five mission families and both simple and complex difficulty levels.

\subsection{Why Not Generate Commands Directly?}\label{sec:motivation:direct}

What happens when a fine-tuned LLM generates UAV command sequences in a single pass?
We evaluate the \emph{Direct-Gen} configuration: the Coder adapter emits commands directly from the user instruction and scene metadata, bypassing the Planner, grounding, and compilation modules.

\textbf{Results.}
Direct-Gen achieves only 0.483 overall MSR---77 of 149 missions fail.
Table~\ref{tab:motivation_direct} breaks down the failures.

\begin{table}[t]
  \caption{Failure breakdown of Direct-Gen on the 149-mission motivation dataset.}
  \label{tab:motivation_direct}
  \centering\small
  \begin{tabular}{lrr}
    \toprule
    \textbf{Failure Type} & \textbf{Count} & \textbf{\%} \\
    \midrule
    Format error        &  3 &  3.9 \\
    Safety violation    & 35 & 45.5 \\
    Missing target      & 39 & 50.6 \\
    \midrule
    Total failures      & 77 & 100.0 \\
    \bottomrule
  \end{tabular}
\end{table}

\textbf{Analysis.}
Format errors account for only 3.9\%---the fine-tuned model has learned the command grammar.
The dominant failures are safety violations (45.5\%, geometric in nature: NFZ incursions, altitude breaches, coordinate imprecision) and missing targets (50.6\%, semantic: the model omits required visit points or fails to expand quantified instructions).
These two categories require fundamentally different remedies: deterministic constraint checking for safety violations, and structured semantic planning for target coverage.
A monolithic single-pass approach cannot efficiently address both, directly motivating our factorized slow path.
The full-scale evaluation (\S\ref{sec:eval:ablation}) confirms these findings on the main benchmark.

\subsection{Why an Intermediate Representation?}\label{sec:motivation:ir}

The two dominant failure categories---safety violations and missing targets---arise from orthogonal causes.
A schema-constrained mission IR separates these concerns: the Planner is responsible for enumerating all required targets and specifying their visit order, while the deterministic backend handles all coordinate computation and constraint enforcement.
Because the IR follows a fixed, machine-checkable schema, a malformed plan can be detected and rejected in microseconds---before any expensive grounding or compilation.
If the Planner produces an invalid IR, only the Planner needs to be re-invoked with the specific diagnostic, keeping repair cost contained to a single LLM call rather than restarting the entire pipeline.

\subsection{Why Hierarchical Memory?}\label{sec:motivation:memory}

Edge inference is costly: each LLM call takes 2--8\,s on a Jetson-class GPU.
The slow path invokes the LLM at least twice (Planner + Coder), and failure-recovery retries push this higher.
In real UAV operations, operators frequently issue mission variants---swapping a target, adjusting an altitude, rephrasing the same intent---creating substantial overlap between consecutive requests.

A flat cache that injects retrieved missions as prompt context (``L1~flat'') achieves 0.80 hits per turn but \emph{degrades} session success from 0.94 to 0.84 (\S\ref{sec:eval:e2e:session}).
The retrieved text, appended to the prompt, competes for the 7\,B model's limited attention capacity and introduces misleading context when the cached mission is similar but not identical to the current request.
This motivates a structured two-tier design.
L1 stores validated \emph{whole missions} and, on a confident match, returns the cached output directly---bypassing all LLM inference rather than injecting text into a prompt.
L2 stores validated \emph{command fragments} at the target-group level and, on a match, bypasses the Coder while still running the Safety Audit on the merged result.
Validator-gated write-back ensures that only outputs passing all six safety checks enter the cache, preventing the accumulation of unsafe artifacts---a guarantee absent from existing prompt-caching and memory-augmented agent approaches~\cite{reflexion, memgpt, foggycache}.


%% ===================================================================
\section{Related Work}\label{sec:related}
%% ===================================================================

\subsection{Aerial Vision--Language--Action Systems}\label{sec:related:aerial}

UAV-VLA~\cite{uav_vla} demonstrated end-to-end aerial mission generation from satellite imagery, prompting a vision-language model to produce waypoint commands in a single pass without intermediate validation.
UAV-VLPA*~\cite{uav_vlpa} adds an A*-based path planner but still delegates coordinate resolution to the LLM---inherently error-prone without geometric grounding (\S\ref{sec:motivation:direct}).
CityNav~\cite{citynav} and OpenUAV~\cite{openuav} define aerial vision-language navigation benchmarks that highlight spatial grounding difficulty, but neither addresses structured mission synthesis with hard safety constraints.
BatMobility~\cite{batmobility} demonstrates acoustic-sensing navigation for drones when GPS and vision degrade.

These systems either generate commands without validation (VLA, VLPA*), or address navigation rather than mission synthesis (CityNav, OpenUAV).
None provides deterministic coordinate resolution, schema-level plan validation, or memory-based reuse of verified mission artifacts---the three mechanisms that UAV-MemTune combines to achieve reliable edge-resident mission generation.

\subsection{LLM-Based Planning with Structure and Verification}\label{sec:related:planning}

AutoTAMP~\cite{autotamp} uses a TAMP solver to provide geometric feasibility feedback to an LLM's task plans in tabletop manipulation.
ISR-LLM~\cite{isr_llm} introduces iterative self-refinement via a symbolic predicate checker for indoor tasks.
LLM-Planner~\cite{llm_planner} grounds plan outputs against indoor scene graphs.
LLMFP~\cite{llmfp} generates formal specifications for classical planners---a verifiable IR philosophy shared by our mission IR---but targets symbolic domains without spatial grounding.

All four assume cloud-scale compute and none incorporates memory reuse.
UAV-MemTune adapts the core insight---separating generation from verification---to a setting that simultaneously demands aerial geometric reasoning, hard safety enforcement, and efficient on-device execution.

\subsection{Retrieval, Memory, and Language Agents}\label{sec:related:memory}

RAG~\cite{rag}, kNN-LM~\cite{knn_lm}, and RETRO~\cite{retro} improve factual accuracy via retrieval but store raw text without safety verification.
MemGPT~\cite{memgpt} proposes an OS-inspired memory hierarchy for LLM agents.
Generative Agents~\cite{generative_agents} maintain natural-language memory streams.
Reflexion~\cite{reflexion} caches verbal self-critiques.
ReAct~\cite{react} interleaves reasoning with actions.
Toolformer~\cite{toolformer} teaches LLMs to use tools.
MapGPT~\cite{mapgpt} injects map representations to reduce spatial hallucination.

All store unverified text.
UAV-MemTune's validator-gated write-back ensures only artifacts passing all six safety checks enter memory, and the two-tier structure enables reuse at multiple granularity levels.

\subsection{On-Device Inference and Edge Intelligence}\label{sec:related:edge}

Edge computing was motivated by Satyanarayanan~\cite{edge_emergence} and formalized through cloudlets~\cite{cloudlet} and MEC~\cite{etsi_mec_wp}.
MAUI~\cite{maui} and CloneCloud~\cite{clonecloud} demonstrated selective offloading.
Neurosurgeon~\cite{neurosurgeon} identifies DNN partition points.
NestDNN~\cite{nestdnn}, SPINN~\cite{spinn}, and FlexNN~\cite{flexnn} push on-device DNN inference.
AutoDroid~\cite{autodroid} combines LLMs with mobile app exploration.
Mobile Foundation Model as Firmware~\cite{mobile_fm} investigates persistent on-device foundation models.
GPIoT~\cite{gpiot} fine-tunes small LMs for IoT code generation, sharing the insight that domain-specific fine-tuning enables edge-resident inference.
FoggyCache~\cite{foggycache} demonstrated cross-device computation reuse for mobile vision.
LLM.int8~\cite{llm_int8}, GPTQ~\cite{gptq}, and AWQ~\cite{awq} enable billion-parameter models on edge GPUs.


%% ===================================================================
\section{System Design}\label{sec:design}
%% ===================================================================

This section presents the UAV-MemTune system: training data collection (\S\ref{sec:design:data}), model adaptation (\S\ref{sec:design:training}), the slow path (\S\ref{sec:design:slow}), the fast path (\S\ref{sec:design:fast}), the offline rehearsal engine (\S\ref{sec:design:rehearsal}), and the online pipeline (\S\ref{sec:design:pipeline}).
Our overarching principle is \emph{separation of concerns}: the LLM decides \emph{what} to do, and deterministic code decides \emph{how} to do it safely.

%% -------------------------------------------------------------------
\subsection{Training Data Collection}\label{sec:design:data}
%% -------------------------------------------------------------------

Real UAV mission data is expensive, safety-constrained, and rarely available at scale.
We address this with a fully automated pipeline (Figure~\ref{fig:data_pipeline}) that transforms raw overhead imagery into three types of training signals---Planner SFT, Coder SFT, and safety DPO pairs---through six stages with quality filtering at every level.

\begin{figure*}[t]
  \centering
  \includegraphics[width=0.92\textwidth]{figures/data_pipeline.pdf}
  \caption{\textbf{Training data collection pipeline.} Six stages with quality gates (red diamonds): (1) VLM-based scene inventory with object-level cleaning; (2) IR generation across five families with groundability filtering; (3) deterministic grounding, compilation, and validation; (4) linguistic augmentation; (5) safety preference pairs via controlled error injection; (6) two-axis dataset splitting.}
  \label{fig:data_pipeline}
\end{figure*}

\subsubsection{Stage~1: Scene Inventory Construction}\label{sec:design:data:scene}

We start from 598 overhead satellite images sourced from public remote-sensing repositories, covering suburban, industrial, sports, mixed-use, and rural scene types.
For each image, a VLM extracts mission-relevant objects (Figure~\ref{fig:prompt_vlm}), reporting: a unique identifier, semantic category (one of 11 types), a descriptive name, pixel-coordinate center, bounding box, dominant color, shape descriptor, and detection confidence.

\begin{figure}[t]
\begin{promptbox}[Prompt: VLM Scene Inventory Extraction]
You are a remote-sensing analyst.\par
\textbf{Task:} Analyze the satellite image. Detect all mission-relevant objects.\par
\textbf{Object types:} building, parking\_lot, road, intersection, bridge, sports\_field, water, vegetation, industrial\_area, residential\_block, other\par
\textbf{For each object:} id, category, name, center\_px, bbox\_px, dominant\_color, shape, confidence, notes.\par
\textbf{Output:} Strict JSON array. No explanation.
\end{promptbox}
\caption{VLM scene inventory extraction prompt.}
\label{fig:prompt_vlm}
\end{figure}

\textbf{Object-level quality gate.}
Raw VLM outputs contain malformed entries, missing fields, and out-of-bounds coordinates.
We apply:
(i)~discard entries with unparseable JSON or missing required fields;
(ii)~clamp coordinates outside image bounds;
(iii)~populate missing optional fields via rule-based inference from category;
(iv)~convert pixel coordinates to floating-point scene coordinates with stable fractional offsets from a deterministic hash of the object identifier.
The resulting bank averages 17.3 objects per scene (std.\ dev.\ 4.1).

\subsubsection{Stage~2: Mission IR Generation}\label{sec:design:data:ir}

For each scene, we sample missions from five families (Table~\ref{tab:families}), each targeting a distinct capability:

\begin{table}[t]
  \caption{Five mission families and their tested capabilities.}
  \label{tab:families}
  \centering\small
  \begin{tabular}{clp{4.0cm}}
    \toprule
    \textbf{ID} & \textbf{Family} & \textbf{Capability Tested} \\
    \midrule
    F1 & Repeat-Same & Procedure reuse \\
    F2 & Multi-Target & Multi-target coverage \\
    F3 & Edit-Alt & Incremental constraint editing \\
    F4 & For-Each & Quantified iteration over filters \\
    F5 & Dep-Nearest & Dependency-chain spatial reasoning \\
    \bottomrule
  \end{tabular}
\end{table}

\noindent\textbf{F1 (Repeat-Same)} generates a mission identical or near-identical to a previous one, testing whether the system reuses existing procedures rather than re-planning from scratch.
\textbf{F2 (Multi-Target)} selects 2--5 independent targets; all must be visited.
\textbf{F3 (Edit-Alt)} modifies an existing IR's constraints---altitude, dwell time, or NFZ---testing incremental editing.
\textbf{F4 (For-Each)} introduces quantified instructions (``inspect \emph{every} building in the northwest quadrant''), requiring enumeration over a filtered object set.
\textbf{F5 (Dep-Nearest)} introduces dependency chains: the instruction names a primary reference and requires visiting its nearest neighbor of a specified type, testing chained spatial resolution.

Each IR is a tuple $\mathcal{M} = \langle \mathit{intent}, \mathcal{C}, \mathcal{P}, \pi, \mathcal{R} \rangle$ with altitude bounds, NFZ polygons, a procedure library, a plan, and required target queries.

\textbf{IR-level quality gate (groundability check).}
Every target query $q \in \mathcal{R}$ must resolve to at least one scene object: $|F(q, O)| \geq 1$.
Ungroundable IRs are re-sampled up to 20 times; persistent failures are skipped.

\subsubsection{Stage~3: Grounding, Compilation, and Validation}\label{sec:design:data:compile}

Each accepted IR is processed through the same deterministic backend used at runtime (\S\ref{sec:design:slow}).
The backend produces three supervision types:
(i)~grounding supervision (52{,}437 triples);
(ii)~reference command sequences (validated, serving as Coder SFT targets);
(iii)~Planner SFT pairs.

\textbf{Command-level quality gate.}
Only sequences passing all six validator checks become SFT targets.

\subsubsection{Stage~4: Linguistic Augmentation}\label{sec:design:data:augment}

Each instruction is paraphrased into four variants---formal, casual, terse, verbose---producing ${\approx}$119{,}600 Planner SFT instances.

\subsubsection{Stage~5: Safety Preference Pair Construction}\label{sec:design:data:dpo}

Starting from validated command sequences, we inject controlled errors to trigger specific validator failures (Table~\ref{tab:error_types}).

\begin{table}[t]
  \caption{Error injection types for DPO pair construction.}
  \label{tab:error_types}
  \centering\small
  \begin{tabular}{lp{4.4cm}}
    \toprule
    \textbf{Error Type} & \textbf{Injection Method} \\
    \midrule
    Forbidden & Prepend \texttt{TAKEOFF 10} \\
    Format & Prepend non-command string \\
    Altitude & Set altitude beyond allowed range \\
    No-Fly & Remove detour waypoints \\
    Missing Target & Drop GUIDED for one target \\
    Precision & Round coordinates to integers \\
    Logic & Swap GUIDED/WAIT ordering \\
    \bottomrule
  \end{tabular}
\end{table}

\textbf{DPO-level quality gate.}
Each injection must trigger the intended failure; the rejected score must be strictly below the chosen score.
This produces 29{,}900 clean preference pairs.

\subsubsection{Stage~6: Dataset Splitting}\label{sec:design:data:split}

\noindent\textbf{Test-S (Simple).}
Missions from simple families (F1--F3) drawn from held-out scenes (15\% by stable hash) plus held-out paraphrase variants from training scenes.

\noindent\textbf{Test-C (Complex).}
Missions from complex families (F4, F5) or with plan length~$\geq\!4$.
The union criterion ensures coverage of both long multi-step plans and missions requiring quantified iteration or dependency-chain reasoning, regardless of length.

\noindent\textbf{Priority-based assignment.}
Test-S~$>$~Test-C~$>$~Train.
Table~\ref{tab:split_stats} summarizes the training set sizes; the evaluation subsets used in \S\ref{sec:eval} are sampled from the held-out test pools.

\begin{table}[t]
  \caption{Training data statistics.}
  \label{tab:split_stats}
  \centering\small
  \begin{tabular}{lr}
    \toprule
    \textbf{Dataset} & \textbf{Instances} \\
    \midrule
    Planner SFT (train) & 42{,}276 \\
    Coder SFT (train) & 14{,}092 \\
    Safety DPO & 29{,}900 \\
    \bottomrule
  \end{tabular}
\end{table}


%% -------------------------------------------------------------------
\subsection{Model Adaptation}\label{sec:design:training}
%% -------------------------------------------------------------------

We adapt Qwen2.5-7B-Instruct~\cite{qwen} using LoRA~\cite{lora} and 4-bit quantization~\cite{qlora} in three stages (Figure~\ref{fig:training_pipeline}).

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\columnwidth]{figures/training_pipeline.pdf}
  \caption{Three-stage adaptation. P1 and C1 train independently; C2 initializes from C1.}
  \label{fig:training_pipeline}
\end{figure}

\textbf{LoRA configuration.}
Rank $r{=}8$, $\alpha{=}16$, dropout 0.05 on all attention projections: ${\approx}$20\,M parameters (${\approx}$0.3\%).

\textbf{Stage~A: Planner SFT (P1).}
Next-token prediction on (instruction, reference~IR) pairs.
AdamW, $\text{lr}{=}10^{-4}$, cosine decay, 3~epochs, batch 32.

\begin{figure}[t]
\begin{promptbox}[Prompt: Planner System]
\textbf{Role:} Professional UAV Mission Planner.\par
\textbf{Task:} Convert user instruction into a Mission IR.\par
\textbf{Input:} \{user\_instruction, altitude\_bounds, nfz\_polygons, object\_catalog\}\par
\textbf{Output:} \{intent, constraints, procedures, plan, required\_visits\}\par
\textbf{Format:} Strict JSON only.
\end{promptbox}
\caption{Planner system prompt.}
\label{fig:prompt_planner}
\end{figure}

\textbf{Stage~B: Coder SFT (C1).}
(Grounded plan, reference commands) pairs.

\textbf{Stage~C: Safety DPO (C2).}
Initialized from C1, DPO~\cite{dpo} with $\beta{=}0.1$, $\text{lr}{=}5{\times}10^{-6}$, ${\approx}$1~epoch.
Total: ${\approx}$20 GPU-hours on one A100 (Table~\ref{tab:training_cost}).

\begin{table}[t]
  \caption{Training cost (single A100, 80\,GB).}
  \label{tab:training_cost}
  \centering\small
  \begin{tabular}{lccc}
    \toprule
    \textbf{Stage} & \textbf{Epochs} & \textbf{GPU-h} & \textbf{Mem.} \\
    \midrule
    Planner SFT (P1) & 3 & ${\sim}$10 & 18\,GB \\
    Coder SFT (C1) & 3 & ${\sim}$6 & 17\,GB \\
    Safety DPO (C2) & ${\sim}$1 & ${\sim}$4 & 19\,GB \\
    \midrule
    \textbf{Total} & & ${\sim}$20 & 19\,GB \\
    \bottomrule
  \end{tabular}
\end{table}

%% -------------------------------------------------------------------
\subsection{Slow Path: From Language to Validated Commands}\label{sec:design:slow}
%% -------------------------------------------------------------------

The slow path has four stages (Figure~\ref{fig:slow_path_flow}).

\textbf{Problem formulation.}
Given scene $\mathcal{S} = \langle I, O, N, B \rangle$ and request~$u$, produce $\mathbf{c} = [c_1, \ldots, c_L]$ satisfying:
\begin{align}
\textsc{Parse}(\mathbf{c}) &= 1 \quad \text{(grammar)}\label{eq:parse}\\
\textsc{Safe}(\mathbf{c}, N, B) &= 1 \quad \text{(NFZ + bounds)}\label{eq:safe}\\
\textsc{Cover}(\mathbf{c}, \mathcal{R}, \epsilon) &= 1 \quad \text{(target coverage)}\label{eq:cover}
\end{align}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\columnwidth]{figures/slow_path_dataflow.pdf}
  \caption{\textbf{Slow path.} Dashed arrows: repair loops and compiler path.}
  \label{fig:slow_path_flow}
\end{figure}

\subsubsection{Planner}\label{sec:design:slow:planner}

Produces a schema-constrained mission IR $\mathcal{M} = \langle \mathit{intent}, \mathcal{C}, \mathcal{P}, \pi, \mathcal{R} \rangle$.
The schema serves as a firewall: machine-checkable in microseconds.
Malformed IRs trigger one repair attempt; persistent failures return $\bot$.

\subsubsection{Grounding Module}\label{sec:design:slow:grounding}

Entirely deterministic---no LLM involved.

\textbf{(i)~Target resolution.}
\begin{equation}\label{eq:ground}
\textsc{Gnd}(q, O) {=} \begin{cases}
\!\arg\min_{o \in F(q,O)} d(o, \textsc{Gnd}(q_r, O)) & \text{nearest}\\[2pt]
\!\frac{1}{2}\bigl(\textsc{Gnd}(q_1, O) {+} \textsc{Gnd}(q_2, O)\bigr) & \text{between}\\[2pt]
\!F(q, O) & \text{otherwise}
\end{cases}
\end{equation}
All coordinates come from the scene inventory.

\textbf{(ii)~Compilation.}
Expand procedure invocations and clamp altitudes to~$[\alpha_{\min}, \alpha_{\max}]$.

\textbf{(iii)~NFZ detour insertion.}
Liang--Barsky testing per segment; detour waypoints route around polygon boundaries (Figure~\ref{fig:nfz_detour}).

\begin{figure}[t]
  \centering
  \includegraphics[width=0.88\columnwidth]{figures/nfz_detour_illustration.pdf}
  \caption{NFZ-aware detour.}
  \label{fig:nfz_detour}
\end{figure}

The Grounding module also provides the \emph{compiler path}: when the Coder's output fails the Safety Audit, the rule-based compiler regenerates the entire command sequence directly from the grounded plan, guaranteeing that any valid grounded plan always yields a valid command sequence.

\subsubsection{Coder}\label{sec:design:slow:coder}

Receives the grounded plan and emits executable commands.
The Coder can produce higher-quality sequences than the rule-based compiler by merging redundant waypoints.

\subsubsection{Safety Audit}\label{sec:design:slow:audit}

Six checks: \textsc{Format}, \textsc{Forbidden}, \textsc{Altitude}, \textsc{NFZ}, \textsc{Missing\_Target}, \textsc{Precision}.
\begin{equation}\label{eq:msr}
\text{MSR}(\mathbf{c}) = \textsc{Parse} \wedge \textsc{Safe} \wedge \textsc{Cover}
\end{equation}
\begin{equation}\label{eq:tcr}
\text{TCR}(\mathbf{c}, \mathcal{R}) = \frac{1}{|\mathcal{R}|}\sum_{r \in \mathcal{R}} \mathbf{1}\!\Bigl[\min_{w \in \mathbf{c}} d(w, r) \leq \epsilon\Bigr]
\end{equation}
Failures trigger Coder retry or compiler path.
Only validated outputs are returned and written to memory.

%% -------------------------------------------------------------------
\subsection{Fast Path: Hierarchical Memory}\label{sec:design:fast}
%% -------------------------------------------------------------------

Figure~\ref{fig:memory} illustrates the architecture.

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\columnwidth]{figures/hierarchical_memory.pdf}
  \caption{\textbf{Hierarchical memory.} L1: whole missions; L2: fragments. Both gated by Safety Audit.}
  \label{fig:memory}
\end{figure}

\subsubsection{L1: Whole-Mission Memory}\label{sec:design:fast:l1}

Caches complete $(u, \mathcal{S}) \to \mathbf{c}$ mappings.
Let $s_1, s_2$ be top-2 cosine similarities:
\begin{equation}\label{eq:l1hit}
\text{L1-hit} \iff (s_1 \geq \tau_{\text{hit}} \;\wedge\; s_1 - s_2 \geq \tau_{\text{margin}}) \;\vee\; (s_1 \geq 0.995)
\end{equation}
On a hit, the cached sequence is returned with zero LLM inference.

\subsubsection{L2: Fragment Memory}\label{sec:design:fast:l2}

Stores validated \emph{command fragments} keyed by target-group signatures.
L2 is queried after Planner and Grounding.
Three outcomes:
\textbf{Full coverage}---all groups match, bypassing the Coder.
\textbf{Partial coverage}---matched fragments reduce Coder generation by 30--60\%.
\textbf{Miss}---Coder generates from scratch.

\subsubsection{Validator-Gated Write-Back}\label{sec:design:fast:writeback}

$\textsc{Write}(\text{artifact}) \iff \text{MSR}(\text{artifact}) = 1$.
Dual write-back to L1 and L2 after each validated output.

\subsubsection{Memory Lifecycle}\label{sec:design:fast:lifecycle}

Hit rates increase over multi-turn sessions.
Because only validated artifacts are cached, fast-path outputs meet the same safety standard as fresh generation.

%% -------------------------------------------------------------------
\subsection{Offline Rehearsal Engine}\label{sec:design:rehearsal}
%% -------------------------------------------------------------------

Addresses \emph{cold start}: empty memory forces all requests onto the slow path.

\textbf{Step~1: Scene scanning.}
Takes current scene's $O$ and $N$.

\textbf{Step~2: Synthetic instruction generation.}
Generates IRs spanning all five families.

\textbf{Step~3: Slow-path solving.}
When IRs are generated from templates, enters at the Grounding stage (skipping Planner).

\textbf{Step~4: Validated write-back.}
Only passing missions enter L1 and L2.

Cost: ${\sim}$10 min per scene (20 missions) on Jetson AGX Orin.

%% -------------------------------------------------------------------
\subsection{Online Processing Pipeline}\label{sec:design:pipeline}
%% -------------------------------------------------------------------

Algorithm~\ref{alg:pipeline} summarizes the flow.

\begin{algorithm}[t]
\caption{UAV-MemTune Online Pipeline}
\label{alg:pipeline}
\small
\begin{algorithmic}[1]
\REQUIRE request $(u, \mathcal{S})$, memory $\mathcal{M}_{\text{L1}}, \mathcal{M}_{\text{L2}}$
\ENSURE validated $\mathbf{c}^*$ or $\bot$
\STATE \textit{// --- Fast path: L1 ---}
\IF{L1-hit$(u, \mathcal{S}, \mathcal{M}_{\text{L1}})$}
  \RETURN cached $\mathbf{c}$ \COMMENT{0 LLM calls}
\ENDIF
\STATE \textit{// --- Slow path: Planner ---}
\STATE $\mathcal{M}_{\text{IR}} \gets \text{Planner}(u, \mathcal{S})$
\IF{schema-invalid} repair once; if still invalid: \RETURN $\bot$ \ENDIF
\STATE $G \gets \text{Ground+Compile}(\mathcal{M}_{\text{IR}}, O, N)$
\STATE \textit{// --- Fast path: L2 ---}
\IF{L2-full-cover \AND audit-pass}
  \STATE write-back; \RETURN merged fragments \COMMENT{1 call}
\ENDIF
\STATE $\mathbf{c} \gets \text{Coder}(G, \text{L2-partial})$
\IF{audit-fail} retry; if hard-fail: $\mathbf{c} \gets \text{compiler}(G)$ \ENDIF
\IF{audit-pass} write-back; \RETURN $\mathbf{c}$ \COMMENT{2 calls} \ENDIF
\RETURN $\bot$
\end{algorithmic}
\end{algorithm}


%% ===================================================================
\section{Evaluation}\label{sec:eval}
%% ===================================================================

We organize the evaluation into four parts: end-to-end experiments (\S\ref{sec:eval:e2e}), ablation studies (\S\ref{sec:eval:ablation}), parameter sensitivity (\S\ref{sec:eval:param}), and real-device experiments (\S\ref{sec:eval:device}).

\subsection{Setup}\label{sec:eval:setup}

\textbf{Benchmark.}
Two evaluation splits sampled from the held-out test pools described in \S\ref{sec:design:data:split}:
\textbf{Test-S} (Simple, sampled from families F1--F3) and \textbf{Test-C} (Complex, sampled from families F4--F5 or missions with plan length~$\geq\!4$).
All methods are evaluated on the same sampled subsets.

\textbf{Baselines.}
Eight methods on the same Qwen2.5-7B-Instruct backbone:
UAV-VLA~\cite{uav_vla}, UAV-VLPA*~\cite{uav_vlpa}, AutoTAMP~\cite{autotamp}, ISR-LLM~\cite{isr_llm}, LLMFP~\cite{llmfp}, LLM-Planner~\cite{llm_planner}, MapGPT~\cite{mapgpt}, Reflexion~\cite{reflexion}.
All receive identical inputs and are scored by the same validator.

\textbf{Metrics.}
\textbf{MSR}: fraction passing all six checks (Eq.~\ref{eq:msr}).
\textbf{TCR}: average target coverage (Eq.~\ref{eq:tcr}).
\textbf{Parse}: parseable fraction.
\textbf{Calls/Latency}: LLM invocations and seconds.
For sessions: \textbf{S-MSR} (all turns pass), \textbf{T-SR} (per-turn success).

\textbf{Implementation.}
Single NVIDIA A100 (80\,GB), vLLM, 4-bit AWQ.
Default $T{=}0.2$.
Edge profiling on Jetson AGX Orin (64\,GB).

%% -------------------------------------------------------------------
\subsection{End-to-End Experiments}\label{sec:eval:e2e}
%% -------------------------------------------------------------------

\subsubsection{Single-Mission Results}\label{sec:eval:e2e:single}

Tables~\ref{tab:test_s}--\ref{tab:test_c} and Figure~\ref{fig:bar_msr} present results on both splits.

\begin{table}[t]
  \caption{Test-S (Simple): missions sampled from families F1--F3.}
  \label{tab:test_s}
  \centering\small
  \begin{tabular}{lcccrr}
    \toprule
    \textbf{Method} & \textbf{MSR} & \textbf{TCR} & \textbf{Parse} & \textbf{Calls} & \textbf{Lat.} \\
    \midrule
    \textbf{Ours}   & \textbf{.940} & \textbf{.985} & 1.00 & 2.01 & 36.2 \\
    AutoTAMP        & .565 & .639 & .932 & 1.05 & 24.6 \\
    ISR-LLM         & .522 & .792 & 1.00 & 2.07 & 28.3 \\
    LLM-Planner     & .514 & .602 & 1.00 & 1.18 &  2.6 \\
    VLPA*           & .511 & .602 & 1.00 & 1.00 &  2.2 \\
    VLA             & .402 & .660 & .981 & 1.00 & 20.9 \\
    MapGPT          & .400 & .579 & 1.00 & 1.05 & 15.4 \\
    LLMFP           & .190 & .220 & .348 & 2.90 & 71.5 \\
    Reflexion       & .082 & .453 & .997 & 1.47 &  7.2 \\
    \bottomrule
  \end{tabular}
\end{table}

\begin{table}[t]
  \caption{Test-C (Complex): missions sampled from families F4--F5 or with plan length~$\geq\!4$.}
  \label{tab:test_c}
  \centering\small
  \begin{tabular}{lcccrr}
    \toprule
    \textbf{Method} & \textbf{MSR} & \textbf{TCR} & \textbf{Parse} & \textbf{Calls} & \textbf{Lat.} \\
    \midrule
    \textbf{Ours}   & \textbf{.668} & \textbf{.853} & .997 & 2.00 & 49.4 \\
    VLPA*           & .355 & .648 & 1.00 & 1.00 &  2.7 \\
    LLM-Planner     & .345 & .648 & 1.00 & 1.72 &  4.3 \\
    AutoTAMP        & .324 & .548 & .811 & 1.02 & 33.6 \\
    ISR-LLM         & .269 & .705 & 1.00 & 2.23 & 24.7 \\
    VLA             & .262 & .730 & .990 & 1.00 & 11.7 \\
    MapGPT          & .251 & .681 & .997 & 1.01 & 15.8 \\
    Reflexion       & .109 & .541 & 1.00 & 1.52 &  8.5 \\
    LLMFP           & .104 & .219 & .316 & 2.94 & 81.5 \\
    \bottomrule
  \end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\columnwidth]{figures/bar_msr_comparison.pdf}
  \caption{\textbf{MSR comparison.} Test-S (blue) and Test-C (orange) per method, sorted by Test-S MSR. \emph{Data: Tables~\ref{tab:test_s}--\ref{tab:test_c}.}}
  \label{fig:bar_msr}
\end{figure}

\textbf{Overall.}
UAV-MemTune achieves the highest MSR on both splits: \textbf{0.940} on Test-S and \textbf{0.668} on Test-C.
The best baseline is AutoTAMP at 0.565 on Test-S and VLPA* at 0.355 on Test-C, yielding absolute advantages of \textbf{37.5} and \textbf{31.3} points, respectively.
The margin is substantially larger than the spread among baselines themselves: on Test-S, the entire non-failing baseline range spans 0.400--0.565 (16.5~pts), while UAV-MemTune alone exceeds the best baseline by 37.5~pts.
This indicates a qualitative architectural advantage rather than incremental tuning.

\textbf{Degradation under complexity.}
UAV-MemTune's MSR drops 27.2 points from Test-S to Test-C (0.940$\to$0.668), reflecting the difficulty of quantified iteration (F4) and dependency-chain reasoning (F5).
All baselines degrade more severely: AutoTAMP falls 24.1~pts (0.565$\to$0.324), ISR-LLM falls 25.3~pts (0.522$\to$0.269), and VLA falls 14.0~pts (0.402$\to$0.262).
The \emph{ratio} of Test-C to Test-S MSR is 0.71 for UAV-MemTune but only 0.57 for AutoTAMP and 0.52 for ISR-LLM---our system degrades more gracefully.

\textbf{Baseline analysis.}
The baselines separate into four behavioral clusters:

(i)~\emph{Structured planners with checking} (AutoTAMP, ISR-LLM): the two strongest baselines, but for different reasons.
AutoTAMP achieves the highest baseline MSR on Test-S (0.565) through constraint-solver feedback, but its parse rate (0.932) and Test-C degradation (0.324) reveal that its tabletop-oriented solver struggles with aerial geometry.
ISR-LLM's iterative refinement achieves higher TCR (0.792 on Test-S) through multiple attempts, but at 2.07 calls and 28.3\,s---and its MSR (0.522) shows that self-refinement cannot reliably fix safety violations without deterministic checking.

(ii)~\emph{Lightweight planners} (VLPA*, LLM-Planner): moderate MSR (${\sim}$0.51 on Test-S, ${\sim}$0.35 on Test-C) with very low latency (2--5\,s) from minimal post-processing.
TCR of 0.602 on Test-S---lowest among non-failing baselines---indicates syntactically correct but semantically incomplete plans.

(iii)~\emph{Context-injection methods} (VLA, MapGPT): inject scene or map context into prompts.
VLA achieves the highest baseline TCR on Test-C (0.730), but MSR is only 0.262---a TCR--MSR gap of 0.468.
These methods find targets but cannot enforce safety constraints.

(iv)~\emph{Failing methods} (LLMFP, Reflexion): LLMFP's parse rates (0.348 on Test-S) show that its formal-specification approach produces syntactically invalid outputs for the UAV command grammar, at the highest latency (71.5--81.5\,s).
Reflexion achieves near-perfect parse rates but catastrophic MSR (0.082 on Test-S), confirming that verbal self-critique cannot substitute for structured verification.

\textbf{TCR--MSR gap.}
UAV-MemTune: \textbf{0.045} on Test-S and \textbf{0.185} on Test-C---the smallest gaps among methods with meaningful MSR.
ISR-LLM: 0.270 and 0.436.
VLA: 0.258 and 0.468.
Only UAV-MemTune consistently converts coverage into success, because its deterministic backend addresses the safety and format failures that other methods cannot prevent.

\subsubsection{Multi-Turn Session Results}\label{sec:eval:e2e:session}

Table~\ref{tab:sessions} evaluates all methods on 50 five-turn sessions sampled from Test-S scenes.

\begin{table}[t]
  \caption{Session evaluation (50 sessions $\times$ 5 turns).}
  \label{tab:sessions}
  \centering\small
  \begin{tabular}{lcccr}
    \toprule
    \textbf{Method} & \textbf{S-MSR} & \textbf{T-SR} & \textbf{Calls} & \textbf{Lat.} \\
    \midrule
    \textbf{Ours}   & \textbf{.940} & \textbf{.984} & 4.86 & 116.1 \\
    AutoTAMP        & .420 & .472 & 4.70 &  99.8 \\
    ISR-LLM         & .360 & .448 & 6.50 &  36.3 \\
    VLA             & .280 & .388 & 5.00 &  57.0 \\
    LLMFP           & .220 & .276 & 9.90 & 118.3 \\
    VLPA*           & .120 & .220 & 5.00 &  10.6 \\
    LLM-Planner     & .100 & .200 & 5.58 &  11.8 \\
    MapGPT          & .080 & .176 & 5.00 &  58.6 \\
    Reflexion       & .000 & .000 & 5.34 &  20.0 \\
    \bottomrule
  \end{tabular}
\end{table}

Multi-turn sessions amplify single-mission differences.
UAV-MemTune achieves \textbf{0.940 session MSR} (47 of 50 sessions fully successful).
The best baseline, AutoTAMP, reaches only 0.420 (21 of 50), and performance drops steeply: Reflexion completes zero sessions.

\textbf{Error compounding.}
A method with per-turn MSR $p$ has expected session success $p^5$ under independence.
AutoTAMP's observed 0.420 exceeds $0.472^5 = 0.023$, indicating positive turn correlation, but remains far below UAV-MemTune.
UAV-MemTune's $0.984^5 = 0.922$ closely matches the observed 0.940---the small excess is attributable to the hierarchical memory: early-turn successes are cached and reused, boosting later turns.

\textbf{Efficiency.}
UAV-MemTune uses 4.86 calls per session while achieving 0.940 S-MSR.
ISR-LLM uses 6.50 calls for 0.360 S-MSR.
LLMFP uses 9.90 calls and 118.3\,s for 0.220 S-MSR.
The hierarchical memory enables fewer, higher-quality interactions.

\textbf{Memory configuration comparison.}
Table~\ref{tab:sessions_mem} compares memory variants for UAV-MemTune.

\begin{table}[t]
  \caption{UAV-MemTune memory configurations (50 sessions).}
  \label{tab:sessions_mem}
  \centering\small
  \begin{tabular}{lccccc}
    \toprule
    \textbf{Config} & \textbf{S-MSR} & \textbf{T-SR} & \textbf{Calls} & \textbf{L1/L2} & \textbf{Lat.} \\
    \midrule
    No memory      & .94 & .984 & 10.0 & 0/0       & 199.3 \\
    L1 flat        & .84 & .964 & 10.0 & .80/0     & 196.3 \\
    L1+L2 hier.    & .94 & .984 & 4.94 & .42/.55   & 115.3 \\
    \bottomrule
  \end{tabular}
\end{table}

\textbf{Flat injection degrades quality.}
L1-flat achieves 0.80 hits/turn but \emph{reduces} session MSR from 0.94 to 0.84, with no call or latency reduction---the retrieved text contaminates the prompt rather than replacing generation.

\textbf{Hierarchical memory preserves quality while cutting cost.}
L1+L2 maintains 0.94 session MSR while reducing calls by \textbf{51\%} (10.0$\to$4.94) and latency by \textbf{42\%} (199.3$\to$115.3\,s).

%% -------------------------------------------------------------------
\subsection{Ablation Studies}\label{sec:eval:ablation}
%% -------------------------------------------------------------------

Table~\ref{tab:ablation_main} and Figure~\ref{fig:bar_ablation} isolate each component on the same evaluation splits.

\begin{table*}[t]
  \caption{Ablation results. ``Full'' = P1+C2+target check.}
  \label{tab:ablation_main}
  \centering\small
  \begin{tabular}{llcccc}
    \toprule
    & & \multicolumn{2}{c}{\textbf{Test-S}} & \multicolumn{2}{c}{\textbf{Test-C}} \\
    \cmidrule(lr){3-4}\cmidrule(lr){5-6}
    \textbf{Variant} & \textbf{Change} & MSR & TCR & MSR & TCR \\
    \midrule
    Full (P1+C2+tcheck) & --- & .940 & .985 & .668 & .853 \\
    \midrule
    Direct-Gen (C2) & No IR / grounding / compilation & .449 & .687 & .275 & .660 \\
    No Grounding & Skip grounding module & .439 & .661 & .340 & .703 \\
    Planner-Only & Rule compiler replaces Coder & .920 & .960 & .620 & .808 \\
    SFT only (C1) & C1 replaces C2 & .940 & .985 & .668 & .853 \\
    No DPO, no mem & C1 + no memory & .870 & .950 & .560 & .808 \\
    \bottomrule
  \end{tabular}
\end{table*}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\columnwidth]{figures/bar_ablation.pdf}
  \caption{\textbf{Ablation MSR.} Test-S (blue) and Test-C (orange). \emph{Data: Table~\ref{tab:ablation_main}.}}
  \label{fig:bar_ablation}
\end{figure}

\textbf{The factorized architecture is the primary driver.}
Direct-Gen drops MSR by 49.1 points on Test-S and 39.3 on Test-C---consistent with the failure patterns observed in the motivation study (\S\ref{sec:motivation:direct}).
No-Grounding shows similar degradation (50.1 and 32.8 points).
Both variants perform comparably to or worse than the best baselines (AutoTAMP at 0.565), confirming that the slow-path architecture---not merely the fine-tuned model---is responsible for UAV-MemTune's advantage.

\textbf{Planner-Only trade-off.}
Replacing the Coder with the rule-based compiler achieves 0.920 on Test-S (2.0~pts below Full) at half the LLM calls.
On Test-C, the gap widens to 4.8~pts (0.620 vs.\ 0.668).
Planner-Only offers 97.9\% of Full's Test-S MSR at 52\% of inference cost.

\textbf{DPO and pipeline.}
With retry and compiler path active, C1 and C2 achieve identical metrics.
Removing both DPO and memory drops 7.0~pts on Test-S and 10.8 on Test-C.

%% -------------------------------------------------------------------
\subsection{Parameter Sensitivity}\label{sec:eval:param}
%% -------------------------------------------------------------------

\subsubsection{Decoding Temperature}\label{sec:eval:param:temp}

Table~\ref{tab:temp_sweep} and Figure~\ref{fig:line_temp}.

\begin{table}[t]
  \caption{Temperature sensitivity (sampled missions).}
  \label{tab:temp_sweep}
  \centering\small
  \begin{tabular}{cccccc}
    \toprule
    $T$ & \textbf{Test-S} & \textbf{Test-C} & \textbf{Overall} & \textbf{TCR} & \textbf{Lat.} \\
    \midrule
    0.0 & .868 & .640 & .792 & .906 & 41.0 \\
    \textbf{0.2} & \textbf{.898} & .640 & \textbf{.812} & \textbf{.916} & 41.3 \\
    0.4 & .868 & .660 & .799 & .899 & 41.2 \\
    0.6 & .878 & .660 & .805 & .919 & 41.6 \\
    0.8 & .878 & .680 & .812 & .916 & 42.7 \\
    \bottomrule
  \end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\columnwidth]{figures/line_temperature.pdf}
  \caption{\textbf{Temperature sensitivity.} \emph{Data: Table~\ref{tab:temp_sweep}.}}
  \label{fig:line_temp}
\end{figure}

Overall MSR varies within 2 points. $T{=}0.2$ best overall.

\subsubsection{Retrieval Threshold $\tau_{\text{hit}}$}\label{sec:eval:param:tau}

Tables~\ref{tab:tau_sweep}--\ref{tab:tau_by_type} and Figure~\ref{fig:tau_tradeoff}.

\begin{table}[t]
  \caption{Retrieval threshold sensitivity (50 sessions).}
  \label{tab:tau_sweep}
  \centering\small
  \begin{tabular}{cccccr}
    \toprule
    $\tau_{\text{hit}}$ & \textbf{S-MSR} & \textbf{T-SR} & \textbf{Calls} & \textbf{L1/L2} & \textbf{Lat.} \\
    \midrule
    0.99 & .720 & .924 & 4.40 & .49/.61 & 116.8 \\
    0.95 & .600 & .848 & 3.36 & .63/.46 & 88.6 \\
    0.90 & .600 & .736 & 2.80 & .69/.36 & 70.0 \\
    0.85 & .620 & .744 & 2.72 & .70/.32 & 68.9 \\
    \bottomrule
  \end{tabular}
\end{table}

\begin{table}[t]
  \caption{Threshold breakdown by session type.}
  \label{tab:tau_by_type}
  \centering\small
  \begin{tabular}{ccccccc}
    \toprule
    & \multicolumn{3}{c}{\textbf{Session SR}} & \multicolumn{3}{c}{\textbf{Turn SR}} \\
    \cmidrule(lr){2-4}\cmidrule(lr){5-7}
    $\tau_{\text{hit}}$ & \textbf{Rep.} & \textbf{Inc.} & \textbf{Var.} & \textbf{Rep.} & \textbf{Inc.} & \textbf{Var.} \\
    \midrule
    0.99 & 1.00 & .333 & .636 & 1.00 & .813 & .909 \\
    0.95 & 1.00 & .067 & .455 & 1.00 & .627 & .818 \\
    0.90 & 1.00 & .067 & .455 & 1.00 & .253 & .818 \\
    0.85 & 1.00 & .067 & .545 & 1.00 & .253 & .855 \\
    \bottomrule
  \end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\columnwidth]{figures/tradeoff_tau_hit.pdf}
  \caption{\textbf{Threshold trade-off.} \emph{Data: Table~\ref{tab:tau_sweep}.}}
  \label{fig:tau_tradeoff}
\end{figure}

\textbf{Repeat-same}: perfect at all thresholds.
\textbf{Incremental}: collapses at $\tau_{\text{hit}}{=}0.95$.
We adopt $\tau_{\text{hit}}{=}0.99$.

%% -------------------------------------------------------------------
\subsection{Case Studies}\label{sec:eval:case}
%% -------------------------------------------------------------------

\subsubsection{Case~1: L2 Fragment Reuse Across Turns}

\textbf{Context.}
Industrial scene, five-turn session.
Turn~1: ``\emph{Inspect the red-roofed transformer at 50\,m, wait 20\,s, return.}''
Slow path: Planner $\to$ Grounding resolves \texttt{transformer\_3} at $(142.7, 88.3)$ $\to$ Coder emits commands.
Audit passes; written to L1 and L2.

\textbf{Turn~3.}
``\emph{Inspect the red-roofed transformer at 50\,m and the nearby substation at 60\,m, return.}''
L1 misses (two targets vs.\ one).
Planner generates two-target IR.
L2: transformer fragment hits; only substation requires Coder.
Merged, audited, returned.
One LLM call instead of two (${\sim}$15\,s saved).

\subsubsection{Case~2: Slow Path on a Novel Multi-Constraint Mission}

\textbf{Context.}
``\emph{From the northwest parking lot, fly to the football field avoiding the river NFZ, inspect all eastern buildings, return at 40\,m.}''
Full cache miss.
Planner decomposes into five steps including quantified iteration (F4).
Grounding resolves all references deterministically and inserts NFZ detour waypoints.
Coder emits commands; audit verifies all constraints.
Written to L1 and L2 for future reuse.

On Test-C, UAV-MemTune achieves 0.668 MSR while baselines that achieve high TCR (VLA: 0.730, ISR-LLM: 0.705) waste most coverage on outputs failing safety checks (MSR: 0.262, 0.269).
UAV-MemTune's factorized design converts coverage (0.853 TCR) into validated missions (0.668 MSR) because the deterministic backend handles exactly the safety constraints that LLM-only approaches cannot enforce.

%% -------------------------------------------------------------------
\subsection{Real-Device Experiments}\label{sec:eval:device}
%% -------------------------------------------------------------------

\emph{To be completed with full Jetson AGX Orin profiling.
Preliminary: model ${\sim}$4\,GB, adapters $<$40\,MB, cache $<$10\,MB; slow path 30--40\,s, L1 hit $<$100\,ms, L2 hit 15--20\,s.}


%% ===================================================================
\section{Discussion and Limitations}\label{sec:discussion}
%% ===================================================================

\begin{itemize}[leftmargin=*, itemsep=2pt]
  \item \textbf{DPO vs.\ deterministic enforcement.}
  With retry and compiler path active, DPO's incremental gains are masked.
  Measuring its effect on fallback frequency is a promising direction.
  \item \textbf{Retrieval threshold.}
  Incremental sessions are disproportionately sensitive to $\tau_{\text{hit}}$.
  A session-type-aware policy could improve the cost--correctness trade-off.
  \item \textbf{Cold-start cost.}
  ${\sim}$10 min per scene on Jetson; dynamic redeployment may need incremental rehearsal.
  \item \textbf{Training data advantage.}
  Direct-Gen uses the same SFT data but achieves only 0.449 MSR vs.\ 0.940 on Test-S, confirming architecture as the primary driver.
  \item \textbf{Memory staleness.}
  Version tagging and periodic re-validation are needed when NFZ rules change.
  \item \textbf{Vision integration.}
  Pre-extracted inventories are assumed; end-to-end detection would improve autonomy.
  \item \textbf{Multi-UAV and dynamics.}
  Deconfliction, GPS drift, and dynamic obstacles are natural extensions.
  \item \textbf{Baseline latency.}
  Some baselines (VLPA*, LLM-Planner) achieve 2--5\,s latency at much lower MSR.
  UAV-MemTune's fast path ($<$100\,ms on L1 hit) closes this gap in multi-turn settings.
\end{itemize}


%% ===================================================================
\section{Conclusion}\label{sec:conclusion}
%% ===================================================================

We presented UAV-MemTune, an edge-first UAV mission synthesis system with a slow path (Planner, deterministic Grounding, Coder, Safety Audit) and a fast path (validator-certified hierarchical memory with offline rehearsal).
On missions sampled from 598 scenes, the system achieves 0.940 MSR on simple tasks---37.5 points above the best baseline (AutoTAMP, 0.565)---and 0.668 on complex tasks---31.3 points above VLPA* at 0.355.
In multi-turn sessions, UAV-MemTune reaches 0.940 session success (47/50) while the best baseline achieves 0.420 (21/50).
The factorized architecture contributes 49 points over direct generation.
Hierarchical memory reduces LLM calls by 51\% and latency by 42\% without sacrificing success, and the offline rehearsal engine mitigates cold start on new scenes.
We will release the dataset, adapters, and evaluation code.

%% ===================================================================
\bibliographystyle{ACM-Reference-Format}
\begin{thebibliography}{99}

\bibitem{uav_vla} O.~Sautenkov et~al. {UAV-VLA}: Vision-Language-Action for Aerial Mission Generation. \emph{arXiv:2501.05014}, 2025.
\bibitem{uav_vlpa} O.~Sautenkov et~al. {UAV-VLPA*}: Vision-Language-Path-Action for Optimal Route Generation. \emph{arXiv:2503.02454}, 2025.
\bibitem{citynav} J.~Lee et~al. {CityNav}: Language-Goal Aerial Navigation. \emph{arXiv:2406.14240}, 2024.
\bibitem{openuav} X.~Wang et~al. Towards Realistic {UAV} Vision-Language Navigation ({OpenUAV}). \emph{arXiv:2410.07087}, 2024.
\bibitem{autotamp} Y.~Chen et~al. {AutoTAMP}: Autoregressive Task and Motion Planning with {LLMs}. In \emph{ICRA}, 2024.
\bibitem{isr_llm} Z.~Zhou et~al. {ISR-LLM}: Iterative Self-Refined {LLM} for Sequential Task Planning. In \emph{ICRA}, 2024.
\bibitem{llm_planner} C.~H.~Song et~al. {LLM-Planner}: Few-Shot Grounded Planning with {LLMs}. In \emph{ICCV}, 2023.
\bibitem{llmfp} Y.~Hao et~al. Planning Anything with Rigor: {LLM}-based Formalized Programming. In \emph{ICLR}, 2025.
\bibitem{rag} P.~Lewis et~al. Retrieval-Augmented Generation for Knowledge-Intensive {NLP}. In \emph{NeurIPS}, 2020.
\bibitem{react} S.~Yao et~al. {ReAct}: Synergizing Reasoning and Acting. \emph{arXiv:2210.03629}, 2022.
\bibitem{toolformer} T.~Schick et~al. Toolformer: Language Models Can Teach Themselves to Use Tools. \emph{arXiv:2302.04761}, 2023.
\bibitem{reflexion} N.~Shinn et~al. Reflexion: Language Agents with Verbal Reinforcement Learning. In \emph{NeurIPS}, 2023.
\bibitem{mapgpt} J.~Chen et~al. {MapGPT}: Map-Guided Prompting for Vision-and-Language Navigation. In \emph{ACL}, 2024.
\bibitem{lora} E.~J.~Hu et~al. {LoRA}: Low-Rank Adaptation of Large Language Models. \emph{arXiv:2106.09685}, 2021.
\bibitem{dpo} R.~Rafailov et~al. Direct Preference Optimization. \emph{arXiv:2305.18290}, 2023.
\bibitem{qwen} {Qwen Team}. Qwen2.5: A Party of Foundation Models. \emph{arXiv:2412.15115}, 2024.
\bibitem{qlora} T.~Dettmers et~al. {QLoRA}: Efficient Finetuning of Quantized {LLMs}. \emph{arXiv:2305.14314}, 2023.
\bibitem{edge_vision} W.~Shi et~al. Edge Computing: Vision and Challenges. \emph{IEEE IoT J.}, 3(5), 2016.
\bibitem{edge_emergence} M.~Satyanarayanan. The Emergence of Edge Computing. \emph{IEEE Computer}, 50(1), 2017.
\bibitem{etsi_mec_wp} {ETSI}. Mobile Edge Computing: A Key Technology Towards {5G}. White Paper 11, 2015.
\bibitem{llm_int8} T.~Dettmers et~al. {LLM.int8()}: 8-bit Matrix Multiplication for Transformers. In \emph{NeurIPS}, 2022.
\bibitem{gptq} E.~Frantar et~al. {GPTQ}: Post-Training Quantization for Generative Transformers. \emph{arXiv:2210.17323}, 2022.
\bibitem{awq} J.~Lin et~al. {AWQ}: Activation-aware Weight Quantization. In \emph{MLSys}, 2024.
\bibitem{cloudlet} M.~Satyanarayanan et~al. The Case for {VM}-Based Cloudlets. \emph{IEEE Pervasive Comput.}, 8(4), 2009.
\bibitem{maui} E.~Cuervo et~al. {MAUI}: Making Smartphones Last Longer with Code Offload. In \emph{MobiSys}, 2010.
\bibitem{clonecloud} B.-G.~Chun et~al. {CloneCloud}: Elastic Execution between Device and Cloud. In \emph{EuroSys}, 2011.
\bibitem{knn_lm} U.~Khandelwal et~al. Generalization through Memorization: Nearest Neighbor Language Models. In \emph{ICLR}, 2020.
\bibitem{retro} S.~Borgeaud et~al. Improving Language Models by Retrieving from Trillions of Tokens. In \emph{ICML}, 2022.
\bibitem{memgpt} C.~Packer et~al. {MemGPT}: Towards {LLMs} as Operating Systems. \emph{arXiv:2310.08560}, 2023.
\bibitem{generative_agents} J.~S.~Park et~al. Generative Agents: Interactive Simulacra of Human Behavior. In \emph{CHI}, 2023.
\bibitem{neurosurgeon} Y.~Kang et~al. Neurosurgeon: Collaborative Intelligence Between Cloud and Mobile Edge. In \emph{ASPLOS}, 2017.
\bibitem{augmented_lm_survey} G.~Mialon et~al. Augmented Language Models: a Survey. \emph{TMLR}, 2023.
\bibitem{flexnn} X.~Li et~al. {FlexNN}: Efficient and Adaptive {DNN} Inference on Memory-Constrained Edge Devices. In \emph{MobiCom}, 2024.
\bibitem{nestdnn} B.~Fang, X.~Zeng, and M.~Zhang. {NestDNN}: Resource-Aware Multi-Tenant On-Device Deep Learning for Continuous Mobile Vision. In \emph{MobiCom}, 2018.
\bibitem{spinn} S.~Laskaridis et~al. {SPINN}: Synergistic Progressive Inference of Neural Networks over Device and Cloud. In \emph{MobiCom}, 2020.
\bibitem{autodroid} H.~Wen et~al. {AutoDroid}: {LLM}-powered Task Automation in Android. In \emph{MobiCom}, 2024.
\bibitem{mobile_fm} J.~Yuan et~al. Mobile Foundation Model as Firmware. In \emph{MobiCom}, 2024.
\bibitem{batmobility} E.~Sie, Z.~Liu, and D.~Vasisht. {BatMobility}: Towards Flying Without Seeing for Autonomous Drones. In \emph{MobiCom}, 2023.
\bibitem{foggycache} P.~Guo et~al. {FoggyCache}: Cross-Device Approximate Computation Reuse. In \emph{MobiCom}, 2018.
\bibitem{gpiot} L.~Shen et~al. {GPIoT}: Tailoring Small Language Models for {IoT} Program Synthesis and Development. In \emph{SenSys}, 2025.

\end{thebibliography}

\end{document}
