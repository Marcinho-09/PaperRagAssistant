# E-mem: Multi-agent based Episodic Context Reconstruction for LLM Agent Memory

Kaixiang Wang1∗, Yidan Lin1∗, Jiong Lou1, Zhaojiacheng Zhou1, Bunyod Suvonov1, Jie Li1

1Shanghai Jiao Tong University, China

# Abstract

The evolution of Large Language Model (LLM) agents towards System 2 reasoning, characterized by deliberative, high-precision problem-solving, requires maintaining rigorous logical integrity over extended horizons. However, prevalent memory preprocessing paradigms suffer from destructive de-contextualization. By compressing complex sequential dependencies into pre-defined structures (e.g., embeddings or graphs), these methods sever the contextual integrity essential for deep reasoning. To address this, we propose E-mem, a framework shifting from Memory Preprocessing to Episodic Context Reconstruction. Inspired by biological engrams, E-mem employs a heterogeneous hierarchical architecture where multiple assistant agents maintain uncompressed memory contexts, while a central master agent orchestrates global planning. Unlike passive retrieval, our mechanism empowers assistants to locally reason within activated segments, extracting context-aware evidence before aggregation. Evaluations on the LoCoMo benchmark demonstrate that E-mem achieves over $54 \%$ F1, surpassing the state-of-the-art GAM by $7 . 7 5 \%$ , while reducing token cost by over $70 \%$ .

# 1. Introduction

Large Language Models (LLMs) have evolved from stochastic text generators into the central cognitive controllers of autonomous agents (Xi et al., 2025; Wang et al., 2024; Mei et al., 2025). Empowered by planning capabilities and external tool integration (Mei et al., 2024), these systems are now transitioning towards System 2 reasoning—characterized by deliberative, sequential problem-solving in dynamic en-

![](images/512a835dd126859535d4c4f5c3e15f02fe5a86de851367e7a3c3fd89a9880a1e.jpg)  
Figure 1. Traditional Memory System vs. E-mem

vironments (Zhang et al., 2022; Yao et al., 2022; Schick et al., 2023). However, this shift to high-precision cognition demands strict adherence to rigorous causal chains. In these scenarios, maintaining extensive history (Zheng et al., 2025) becomes pivotal to preserve the logical integrity essential for deep, long-horizon planning (Park et al., 2023; Wang et al., 2023; Shinn et al., 2023).

Nevertheless, expanding operational horizons presents significant memory challenges. Merely extending context windows often triggers the “Lost-in-the-Middle” phenomenon (Liu et al., 2024), thereby necessitating robust memory management mechanisms (Zhang et al., 2025b; Packer et al., 2023). Existing approaches primarily rely on preprocessing to index memory, mapping raw, unstructured contexts into fixed, pre-defined structures (e.g., static embeddings, knowledge graphs, or hierarchical archives) (Xu et al., 2025; Packer et al., 2023; Hu et al., 2023). While enabling efficient lookup, this strategy results in destructive de-contextualization: by compressing complex sequential dependencies into rigid representations, it disrupts the critical integrity required for deep reasoning (Sarthi et al., 2024; Jimenez Gutierrez et al., 2024). Consequently, such methods struggle to reconstruct complex causal chains or comprehend memories within their original sequential contexts, ultimately yielding suboptimal performance on information-

dense benchmarks like LoCoMo (Maharana et al., 2024).

To address the critical limitations of destructive decontextualization, particularly in scenarios demanding rigorous logical deduction over memory, we introduce E-mem. This framework transitions from Memory Preprocessing to Episodic Context Reconstruction (Figure 1). Inspired by biological engrams, E-mem preserves the full Episodic Context of original experiences. To mitigate the information distortion inherent in ultra-long contexts while ensuring cost-effectiveness for scalable deployment, E-mem adopts a heterogeneous hierarchical Master-Assistant architecture, wherein a central master agent orchestrates global planning, while multiple assistant agents (implemented as small language models) serve as memory nodes. Each assistant agent maintains the raw memory context of a specific segment. For each query, a routing mechanism selectively activates a relevant subset of assistant agents. Crucially, instead of merely retrieving text chunks, these agents execute Episodic Context Reconstruction—a process where they actively ’re-experience’ and reason within the restored native contexts to derive precise, local evidence for the master agent. This mechanism not only mitigates context window constraints and reduces computational costs but also ensures high-fidelity, context-preserving inference, offering a distinct advantage in complex, multi-hop reasoning tasks where traditional retrieval mechanisms often fall short.

Empirical evaluations on LoCoMo (Maharana et al., 2024) and HotpotQA (Yang et al., 2018) confirm that E-mem achieves state-of-the-art performance. The system delivers superior accuracy compared to SOTA baselines while significantly reducing token cost, validating the efficiency of the proposed Episodic Context Reconstruction paradigm.

In summary, our main contributions are as follows:

• Episodic Context Reconstruction. To address the destructive de-contextualization inherent in traditional memory preprocessing, we introduce E-mem, a framework that centered on Episodic Context Reconstruction. Unlike static retrieval methods that sever sequential dependencies, our approach delegates active reasoning to assistant agents. They preserve and process the full context of memory segments locally, ensuring that only logically deduced evidence—rather than raw, noisy fragments—is surfaced to master agents.   
• Heterogeneous Hierarchical Master-Assistant Architecture. We propose E-mem, a scalable framework that decouples high-level planning from memory retention. By coordinating a master agent with lightweight, SLM-based assistant agents, our design mitigates the information loss inherent in preprocessing, ensuring high-fidelity reasoning across long horizons without suffering from the “lost-in-the-middle” phenomenon.

• SOTA Performance with Token Efficiency. Extensive evaluations on LoCoMo and HotpotQA demonstrate that E-mem outperforms strong baselines by an average of $7 . 7 5 \%$ (F1), with notable gains in complex multi-hop $( + 8 . 5 6 \% )$ and temporal reasoning $( + 8 . 8 7 \% )$ . Crucially, these improvements are realized while reducing token cost by over $70 \%$ . These results confirm E-mem as a vital complement to traditional memory paradigms for System 2 reasoning.

# 2. Related Work

Retrieval-Augmented Generation. RAG has established itself as a fundamental paradigm to mitigate LLM hallucination and knowledge obsolescence by grounding generation in external corpora (Lewis et al., 2020; Karpukhin et al., 2020; Guu et al., 2020). While standard frameworks typically employ a vector-based “retrieve-then-generate” pipeline, recent Agentic RAG grants systems greater autonomy in retrieval planning and iterative context refinement (Jiang et al., 2023; Asai et al., 2024; Trivedi et al., 2023; Yao et al., 2022). Despite these advancements in retrieval logic, the underlying storage mechanism remains predominantly reliant on preprocessing. This approach inherently compresses rich sequential contexts into fixed geometric points, risking the loss of fine-grained sequential dependencies essential for reasoning (Liu et al., 2024; Wu et al., 2022; Bulatov et al., 2022).

Memory Systems for Autonomous Agents. Beyond simple retrieval, persistent and adaptive memory systems are critical for agents to maintain long-term interaction coherence. Addressing the finite context window, MemGPT (Packer et al., 2023) employs an operating systeminspired virtual context management technique via hierarchical paging. However, this paradigm relies on swapping fragmented chunks, necessitating redundant re-processing to restore sequential dependencies. Other works focus on optimizing memory structure and active evolution. For instance, G-Memory (Zhang et al., 2025a) introduces a graphbased hierarchical structure to enable navigation between global macro-views and local micro-interactions. Similarly, A-Mem (Xu et al., 2025) adopts a self-evolving framework based on the Zettelkasten method, while GAM (Yan et al., 2025) and ReasoningBank leverage multi-agent deep research and reasoning trajectory storage, respectively. Although recent efforts extend to personalization (Mem0 (Chhikara et al., 2025)) and benchmarking (MemoryBench (Ai et al., 2025)), these approaches remain bound to text-based preprocessing paradigms. By compressing complex contexts into rigid structures, they often disrupt the contextual integrity required for deep reasoning.

In contrast, E-mem introduces Episodic Context Reconstruction, directly preserving full memory contexts. This ap-

![](images/2aed0ae2282e0cca23f37baf1ffc086b9ffb248801117b035f24fe8813c5add3.jpg)

![](images/0e7d8d626d344af497d692437b565448b5f6af4d2d410aac0c68556f3b2c3573.jpg)

![](images/1fcf3659bea82317f17fa51a7e00b44c6f0d3256324adb6b467d9e4c826c5abd.jpg)  
Figure 2. Overview of E-mem

proach ensures seamless inference integrity, serving as a critical complement to existing paradigms for high-precision, complex reasoning tasks.

# 3. Method

Cognitive science defines memory as the re-experience of intact episodic contexts rather than static retrieval (Tulving, 2002). In contrast, prevalent preprocessing paradigms force dynamic inputs into fixed structures, resulting in destructive de-contextualization. This rigid compression disrupts sequential dependencies, severing the contextual integrity essential for deep reasoning.

We propose E-mem, a framework centered on Episodic Context Reconstruction, designed to explicitly preserve uncompressed memory segments and their inherent sequential dependencies. Implemented via a heterogeneous hierarchical architecture, the system functions through a streamlined three-stage process: first, a routing mechanism performs coarse-grained localization to selectively activate relevant archived memory units; subsequently, multiple assistant agents execute parallel fine-grained reasoning within these raw contexts to derive specific evidence; finally, the central master agent aggregates these distributed insights into a coherent, synergistic response.

# 3.1. Architecture

We propose E-mem, a heterogeneous hierarchical architecture designed to scale long-context reasoning by decoupling high-level planning from low-level memory retention. Formally, the system is defined as a collaborative tuple:

$$
\mathcal {F} = \left\langle \mathcal {A} _ {\text {m a s t e r}}, \left\{\mathcal {A} _ {\text {a s s t}} ^ {(i)} \right\} _ {i = 1} ^ {N}, \mathcal {R} \right\rangle , \tag {1}
$$

where ${ \mathcal { A } } _ { \mathrm { m a s t e r } }$ acts as the central planner, $\{ \mathcal { A } _ { \mathrm { a s s t } } ^ { ( i ) } \}$ represents a dynamic set of multiple assistant agents, and $\mathcal { R }$ denotes the multi-pathway semantic routing mechanism.

Master Agent $\scriptstyle \mathcal { A } _ { \mathrm { m a s t e r } } )$ : Global Planner and Synthesizer. The master agent functions as the central orchestrator, decoupled from the burden of raw memory retention. Its primary role is to execute high-level cognitive planning and synthesize distributed evidence into a coherent response. Rather than processing the extensive raw context directly—which would incur prohibitive computational costs—the master agent operates in a sparse global planning space. It delegates the specific memory activation and localization tasks to the routing mechanism and interacts exclusively with the refined outputs from activated memory units. This design ensures that the reasoning process remains computationally tractable and focused on logical deduction, even as the scale of the underlying memory archive expands indefinitely.

Assistant Agents $( \mathcal { A } _ { \bf a s s t } ^ { ( i ) } )$ : Episodic Context Holders. The assistant agents serve as the memory units for parallelized storage and execution. To ensure deployment feasibility and scalability, we instantiate these agents using Small Language Models (SLMs). Uniquely, each assistant A(i)asst $\mathcal { A } _ { \mathrm { a s s t } } ^ { ( i ) }$ employs a dual-representation strategy: it preserves the immutable, complete Episodic Context $\mathcal { E } _ { i }$ for fine-grained local reasoning, while simultaneously maintaining a concise semantic summary $s _ { i }$ used solely for global routing. This architecture allows the system to store extensive histories hierarchically while selectively reconstructing only the most relevant contexts. Formally, only the subset of agents identified by the routing mechanism (denoted as $\ b { A } ^ { * }$ ) is transitioned to the active inference path. This mechanism ensures high-fidelity reasoning by enabling the selected agents to re-experience the original memory context without noise.

Multi-Pathway Routing Mechanism $( \mathcal { R } )$ . To efficiently filter the memory archive, the system employs a dedicated routing mechanism that goes beyond simple summarization. Given a query $q$ , this mechanism executes a multi-pathway policy $\pi$ to generate an activation distribution:

$$
\mathcal {P} _ {a c t} = \pi (q \mid \mathbf {S}, \mathcal {R}) \in [ 0, 1 ] ^ {N}, \tag {2}
$$

where $\mathcal { R }$ synthesizes heterogeneous signals, including global narrative alignment derived from pre-computed summaries $\mathbf { S } = \{ s _ { 1 } , \ldots , s _ { N } \}$ , symbolic entity triggers, and latent semantic vector associations. This design enables scalable, retrieval-based memory access without incurring runtime LLM inference overhead.

# 3.2. Memory Building and Storing

To transform the unbounded input stream into manageable memory units, E-mem implements a block-wise handling strategy. This approach is designed to preserve the full memory contexts, avoiding the information loss typical of vector compression.

Sliding Window Segmentation with Overlap. Given an unbounded input stream $ { \mathcal { X } } ~ = ~ ( x _ { 1 } , x _ { 2 } , \dots )$ , we employ a sliding window strategy to partition it directly into a sequence of discrete Episodic Contexts ${ \bf E _ { \alpha } } = $ $\{ \mathcal { E } _ { 1 } , \mathcal { E } _ { 2 } , \ldots , \mathcal { E } _ { N } \}$ . With a window length $L$ and stride $S < L$ , we introduce an overlap $\delta = L - S$ to preserve local sequential dependencies across boundaries. The $i$ -th context is formally defined as:

$$
\mathcal {E} _ {i} = \left\{x _ {t} \mid (i - 1) S <   t \leq (i - 1) S + L \right\}. \tag {3}
$$

This overlap buffer ensures that tokens at the segment edges retain their immediate predecessor context, thereby maintaining semantic coherence during the routing and reconstruction phases.

Episodic Memory Context Retention and Isolation. Each $\mathcal { E } _ { i }$ explicitly encapsulates the original uncompressed tokens and is maintained by a dedicated assistant agent $\mathcal { A } _ { \mathrm { a s s t } } ^ { ( i ) }$ as a standalone memory unit. Functioning primarily as Archived Memory, these units remain in a dormant state by default. They are selectively transitioned to an active state for immediate inference only when explicitly triggered by the routing mechanism. This retention of the full context enables the system to resume generation directly from original data, ensuring strict logical integrity during reasoning.

Incremental Updates. E-mem supports efficient $O ( 1 )$ streaming updates. New incoming tokens $\Delta x$ are directly appended to the active agent’s current Episodic Context $\mathcal { E } _ { \mathrm { a c t i v e } }$ via standard auto-regression, extending the memory buffer: ${ \mathcal { E } } ^ { \prime } \gets { \mathcal { E } } _ { \mathrm { a c t i v e } } \cup \{ \Delta x \}$ . When the capacity $L$ is reached, the context is solidified as a completed memory unit. A new agent $\boldsymbol { \mathcal { A } } _ { N + 1 }$ is instantiated by carrying over the overlap

region to maintain context flow:

$$
\mathcal {E} _ {N + 1} ^ {\text {i n i t}} = \operatorname {E x t r a c t} \left(\mathcal {E} _ {N}, \text {o v e r l a p} = \delta\right). \tag {4}
$$

This context transfer acts as a continuity bridge, ensuring that sequential flow remains uninterrupted and logically consistent as the system scales linearly.

# 3.3. Memory Activation via Multi-Pathway Routing

E-mem formulates activation as a Hierarchical Associative Routing process, which performs coarse-grained localization to selectively transition memory units from archived memory to active inference. To accommodate the multifaceted nature of recall—ranging from broad narrative intents to precise entity details—we introduce a Multi-Pathway Activation framework. This mechanism routes the input query $q$ through three orthogonal signaling pathways operating in parallel:

• Global Alignment $\left( \mathcal { P } _ { \mathbf { g l o b a l } } \right)$ : Activates memories via macroscopic narrative anchoring. By efficiently computing the dense vector similarity and sparse lexical alignment between the query and the LLM-distilled summaries $( s _ { i } )$ , this pathway leverages the “frozen reasoning” of the summarization phase. It functions as a high-pass semantic filter, capturing the user’s broader intent to exclude irrelevant noise and identify logically relevant segments, thereby mitigating the “lost-in-themiddle” phenomenon while ensuring high scalability.   
• Semantic Association $( \mathcal { P } _ { \mathbf { v e c } } )$ : Activates memories based on implicit latent alignment between the query and the full episodic context $( \mathcal { E } _ { i } )$ . Unlike the summary-based global path, this pathway utilizes highdimensional vector similarity against the raw chunk embeddings. It serves as a robust failsafe to identify chunks that resonate with the query’s abstract intent, specifically compensating for cases where critical semantic nuances may have been lost or distorted during the summarization process.   
• Symbolic Trigger $( \mathcal P _ { { \bf k w } } )$ ): Activates memories via explicit entity matching between the query and the original raw text content. Analogous to how a specific name triggers a flashback, this pathway employs sparse retrieval (e.g., BM25) to detect exact lexical overlaps. This ensures the high-precision recall of unique factual anchors (such as specific IDs or names) that might be omitted in the high-level summaries, guaranteeing that fine-grained details are not overlooked.

Episodic Context Reconstruction via Activation Union. To ensure comprehensive routing we employ a Multi-Source Activation Union strategy. A memory unit $\mathcal { A } _ { \mathrm { a s s t } } ^ { ( i ) }$ undergoes an episodic memory transition from archived to active

(inference-ready) if it receives a valid activation signal from any pathway. Formally, the set of activated agents $\mathcal { A } ^ { \ast }$ is defined as:

$$
\mathcal {A} ^ {*} = \left\{\mathcal {A} _ {\text {a s s t}} ^ {(i)} \mid \mathcal {A} _ {\text {a s s t}} ^ {(i)} \in \mathcal {P} _ {\text {g l o b a l}} \vee \mathcal {A} _ {\text {a s s t}} ^ {(i)} \in \mathcal {P} _ {\text {v e c}} \vee \mathcal {A} _ {\text {a s s t}} ^ {(i)} \in \mathcal {P} _ {\text {k w}} \right\}. \tag {5}
$$

Notably, the total number of retrieved memory chunks, denoted as $\tau$ , can be flexibly adjusted according to the specific requirements of the task. This mechanism ensures that the system aggregates all potentially relevant contexts re-integrating for the subsequent reasoning phase, strictly preserving the integrity of the information required for complex inference.

# 3.4. Synergistic Reasoning and Response Generation

Upon identifying the candidate set $\mathcal { A } ^ { \ast }$ , the system transitions to the phase of parallel Episodic Context Reconstruction. While the router performs coarse-grained localization, the master agent delegates the specific inference burden to the assistants for fine-grained local reasoning. In this process, each activated assistant A(i)asst $\mathcal { A } _ { \mathrm { a s s t } } ^ { ( i ) }$ does not merely retrieve data but actively generates a response by attending to its preserved Episodic Context $\mathcal { E } _ { i }$ . Formally, the assistant scrutinizes the original sequential dependencies within the segment to derive precise semantic evidence $e _ { i }$ , modeled as:

$$
e _ {i} = \Phi_ {\text {a s s t}} (q \mid \mathcal {E} _ {i}), \tag {6}
$$

where $\Phi _ { \mathrm { a s s t } }$ denotes the inference function of the assistant model. This mechanism ensures logical integrity by re-experiencing the raw memory, enabling the extraction of subtle evidence—often missing in compressed summaries—before returning it to the master agent. We categorize this collaborative reasoning process into two modes:

Direct Inference. Tailored for straightforward queries necessitating direct information retrieval, this mode focuses on synthesizing the distributed evidence set $\mathbf { E } = \{ e _ { i } \} _ { i \in \mathcal { A } ^ { * } }$ generated by the assistants. The master agent acts as a central reasoner, aggregating these local snippets to derive a final response $R$ . This global synthesis is modeled as:

$$
R = \Psi_ {\text {m a s t e r}} (q, \mathbf {E}), \tag {7}
$$

where $\Psi _ { \mathrm { m a s t e r } }$ denotes the high-level reasoning function. Beyond simple concatenation, the master agent actively synthesizes the retrieved snippets, resolving semantic conflicts—such as temporal discrepancies—and weaving independent facts into a cohesive logical chain. This hierarchical decoupling ensures rigorous logical integrity while maximizing scalability through parallelized context processing.

Iterative Reasoning. Beyond single-pass retrieval, the E-mem architecture is naturally extensible to an iterative Refine-and-Query framework for complex tasks requiring sequential deduction. In this conceptual protocol, the master

agent maintains a dynamic reasoning trace $S ^ { ( t ) }$ . At each step, should the current information be insufficient, the master agent formulates a targeted sub-query:

$$
q ^ {(t)} = \pi_ {\text {p l a n}} \left(q _ {\text {i n i t}}, S ^ {(t - 1)}\right), \tag {8}
$$

to probe relevant assistant agents. These assistants execute local inference over their encapsulated memory contexts $\mathcal { E } _ { i }$ , yielding context-aware evidence $z _ { i } ^ { ( t ) } = \Phi _ { \mathrm { a s s t } } \dot { ( } q ^ { ( t ) } \mid \mathcal { E } _ { i } )$ The master agent then aggregates these findings to update the global trace $S ^ { ( t ) } \gets \mathrm { A g g } ( S ^ { ( t - 1 ) } , \{ z _ { i } ^ { ( t ) } \} )$ . This cycle facilitates principled multi-step reasoning, terminating upon either trace convergence or a predefined iteration limit.

# 3.5. Optimization: Latent State Caching

For latency-critical scenarios where storage constraints are relaxed, we introduce an optimization that pre-computes and materializes abstract memory states into persistent Key-Value (KV) tensors. By caching these internal neural representations across all model layers, the system bypasses the redundant re-encoding overhead and self-attention computation during state activation. The optimized memory unit $s _ { i }$ is formally instantiated as:

$$
\mathcal {S} _ {i} \leftarrow \operatorname {C a c h e} \left(\left\{\left(K ^ {(\ell)}, V ^ {(\ell)}\right) \right\} _ {\ell = 1} ^ {M}\right). \tag {9}
$$

This strategy effectively trades spatial complexity for temporal efficiency, enabling the near-instantaneous restoration of the full attentional manifold. Consequently, agents can resume inference from a ‘hot’ state, supporting high-precision, interactive reasoning tasks with minimal latency.

# 4. Experiments

We evaluate E-mem against state-of-the-art memory mechanisms for LLM agents, focusing on performance, robustness, and cost. Our analysis addresses three core questions:

RQ1: Comparative Efficacy. How does E-mem compare against state-of-the-art RAG and agentic memory systems on complex long-context reasoning?

RQ2: Component & Scaling Analysis. How do specific architectural components and backbone model sizes impact the system’s overall effectiveness?

RQ3: Cost-Efficiency. Does E-mem achieve a superior trade-off between token consumption and reasoning performance compared to baselines?

# 4.1. Experiment Settings

Dataset. We evaluate E-mem and against competitive baselines on two benchmarks: LoCoMo (Maharana et al., 2024): A benchmark assessing long-term memory in multisession dialogues.It evaluates coherence across long horizons via five sub-tasks five sub-tasks: single-hop retrieval,

Table 1. Results on LoCoMo Benchmark, compared with other outstanding baselines   

<table><tr><td rowspan="2" colspan="2"></td><td colspan="2">Overall</td><td colspan="2">Single-Hop</td><td colspan="2">Multi-Hop</td><td colspan="2">Temporal</td><td colspan="2">Open Domain</td></tr><tr><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td></tr><tr><td rowspan="8">GPT-40-mini</td><td>Long-Context</td><td>37.31</td><td>29.57</td><td>46.68</td><td>37.54</td><td>29.23</td><td>22.76</td><td>25.97</td><td>19.42</td><td>16.87</td><td>13.70</td></tr><tr><td>RAG</td><td>44.73</td><td>39.40</td><td>52.45</td><td>47.94</td><td>27.50</td><td>20.13</td><td>46.07</td><td>40.35</td><td>23.23</td><td>17.94</td></tr><tr><td>A-mem</td><td>39.65</td><td>32.31</td><td>44.65</td><td>37.06</td><td>27.02</td><td>20.09</td><td>45.85</td><td>36.67</td><td>12.14</td><td>12.01</td></tr><tr><td>Mem0</td><td>45.10</td><td>34.92</td><td>47.65</td><td>37.06</td><td>38.72</td><td>27.13</td><td>48.93</td><td>40.15</td><td>28.64</td><td>21.58</td></tr><tr><td>MEMORYOS</td><td>42.84</td><td>35.54</td><td>48.62</td><td>42.99</td><td>35.27</td><td>25.22</td><td>41.15</td><td>30.76</td><td>20.02</td><td>16.52</td></tr><tr><td>LIGHTMEM</td><td>38.44</td><td>34.37</td><td>41.79</td><td>37.83</td><td>29.78</td><td>24.90</td><td>43.71</td><td>39.72</td><td>16.89</td><td>13.92</td></tr><tr><td>GAM</td><td>45.31</td><td>37.78</td><td>47.74</td><td>40.90</td><td>34.84</td><td>27.72</td><td>53.91</td><td>43.93</td><td>26.03</td><td>19.48</td></tr><tr><td>E-mem</td><td>54.17</td><td>44.34</td><td>59.23</td><td>50.58</td><td>42.64</td><td>34.38</td><td>59.82</td><td>44.57</td><td>24.89</td><td>18.15</td></tr><tr><td rowspan="8">Qwen 2.5-14B</td><td>Long-Context</td><td>38.31</td><td>31.89</td><td>46.05</td><td>39.56</td><td>32.08</td><td>24.46</td><td>30.51</td><td>24.45</td><td>14.89</td><td>11.41</td></tr><tr><td>RAG</td><td>38.27</td><td>33.07</td><td>47.87</td><td>42.89</td><td>26.38</td><td>19.54</td><td>30.78</td><td>25.97</td><td>14.16</td><td>10.52</td></tr><tr><td>A-mem</td><td>28.98</td><td>24.47</td><td>33.75</td><td>30.04</td><td>22.09</td><td>15.28</td><td>27.19</td><td>22.05</td><td>13.49</td><td>10.74</td></tr><tr><td>Mem0</td><td>36.04</td><td>29.91</td><td>42.58</td><td>35.15</td><td>31.73</td><td>24.82</td><td>28.96</td><td>26.24</td><td>15.03</td><td>11.28</td></tr><tr><td>MEMORYOS</td><td>40.28</td><td>34.72</td><td>46.33</td><td>41.32</td><td>38.19</td><td>29.26</td><td>32.24</td><td>27.86</td><td>20.27</td><td>15.94</td></tr><tr><td>LIGHTMEM</td><td>31.39</td><td>27.15</td><td>34.92</td><td>31.22</td><td>25.45</td><td>19.61</td><td>32.03</td><td>27.70</td><td>15.81</td><td>11.81</td></tr><tr><td>GAM</td><td>50.41</td><td>43.48</td><td>56.35</td><td>51.07</td><td>38.94</td><td>28.55</td><td>53.76</td><td>50.01</td><td>20.84</td><td>15.09</td></tr><tr><td>E-mem</td><td>57.04</td><td>46.75</td><td>61.14</td><td>52.50</td><td>49.15</td><td>34.87</td><td>63.59</td><td>50.61</td><td>22.38</td><td>18.41</td></tr></table>

Table 2. F1 Score on HotpotQA Benchmark   

<table><tr><td></td><td colspan="3">GPT4o-mini</td><td colspan="3">Qwen2.5-14B</td></tr><tr><td>HotpotQA</td><td>400 F1</td><td>800 F1</td><td>1600 F1</td><td>400 F1</td><td>800 F1</td><td>1600 F1</td></tr><tr><td>Long-Context</td><td>56.56</td><td>49.71</td><td>53.92</td><td>49.75</td><td>46.82</td><td>43.17</td></tr><tr><td>RAG</td><td>52.71</td><td>51.84</td><td>54.01</td><td>51.81</td><td>46.72</td><td>48.36</td></tr><tr><td>A-mem</td><td>33.9</td><td>30.2</td><td>31.37</td><td>27.04</td><td>25.65</td><td>22.92</td></tr><tr><td>Mem0</td><td>32.85</td><td>31.74</td><td>27.41</td><td>30.12</td><td>32.44</td><td>26.55</td></tr><tr><td>MEMORYOS</td><td>26.47</td><td>23.1</td><td>24.16</td><td>24.58</td><td>30.25</td><td>23.13</td></tr><tr><td>LIGHTMEM</td><td>40.93</td><td>35.28</td><td>30.02</td><td>37.30</td><td>27.72</td><td>28.25</td></tr><tr><td>GAM</td><td>54.75</td><td>52.86</td><td>53.71</td><td>48.40</td><td>41.10</td><td>44.32</td></tr><tr><td>E-mem</td><td>61.46</td><td>55.46</td><td>55.76</td><td>61.13</td><td>47.91</td><td>54.87</td></tr></table>

multi-hop reasoning, temporal understanding, open-ended generation, and adversarial hallucination. HotpotQA (Yang et al., 2018): A Wikipedia-based multi-hop QA dataset. To test scalability with ultra-long contexts (over 200K tokens), we adapt it into a streaming setting across three scales (400, 800, and 1600 documents), stress-testing evidence recall from extensive archives.

Baselines. We benchmark E-mem against two categories: Memory-Free Baselines: Direct context processing without explicit maintenance. (1) Long-Context Windowing: Uses a sliding window to segment history into chunks processed independently, selecting the highest-confidence output as the answer. (2) Standard RAG: Retrieves the top- $k$ $k = 2 0$ ) relevant segments via dense vector similarity to augment generation. Memory-Based Systems: We compare against cutting-edge memory-augmented agent frameworks established in 2024–2025, including A-Mem (Xu et al., 2025), Mem0 (Chhikara et al., 2025), MemoryOS (Kang et al., 2025), LightMem (Fang et al., 2025), and GAM (Yan et al., 2025). These methods construct specialized external memory architectures (e.g., hierarchical or graph) to actively curate historical information, aiming to

Table 3. Hallucination analysis of E-mem on the LoCoMo adversarial subset.   

<table><tr><td>assistant</td><td>assistant</td><td></td><td>F1</td><td>BLEU-1</td><td></td><td>F1</td><td>BLEU-1</td></tr><tr><td>Qwen3-0.6B</td><td>85.11</td><td>80.14</td><td>GPT4o-mini</td><td>89.94</td><td>85.51</td><td></td><td></td></tr><tr><td>Qwen3-1.7B</td><td>87.31</td><td>83.17</td><td>GPT4o</td><td>89.37</td><td>86.52</td><td></td><td></td></tr><tr><td>Qwen3-4B</td><td>89.94</td><td>85.51</td><td>Gemini2.5-flash</td><td>93.62</td><td>90.3</td><td></td><td></td></tr><tr><td>Qwen3-8B</td><td>95.74</td><td>88.09</td><td>DeepseekV3</td><td>75.87</td><td>73.4</td><td></td><td></td></tr><tr><td>Qwen3-14B</td><td>95.03</td><td>88.06</td><td>Grok4-fast</td><td>77.80</td><td>75.53</td><td></td><td></td></tr></table>

enhance precision and efficiency in downstream tasks.

Implementation details. Experiments were conducted on four NVIDIA RTX 4090 GPUs. We instantiate E-mem with GPT-4o-mini and Qwen2.5-14B as master agents, supported by a set of Qwen3-4B assistant agents. To ensure a fair comparison, E-mem and all baselines utilize the same master LLM backbone and are restricted to the same number of retrieval rounds. Evaluation is performed using the F1 score and BLEU-1 metrics.

# 4.2. Performance Analysis

Results on LoCoMo Benchmark. Table 1 details the Lo-CoMo evaluation, where E-mem consistently establishes a new state-of-the-art across diverse backbones. Specifically, it surpasses the strongest baseline (GAM) by substantial margins, achieving $+ 8 . 8 6 \%$ on GPT-4o-mini and $+ 6 . 6 3 \%$ on Qwen2.5-14B in overall F1 scores. This performance advantage is critical in complex reasoning tasks like Multi-hop and Temporal subsets, where standard RAG often falters due to severe context fragmentation. Conversely, E-mem significantly boosts Multi-hop F1 by over 10 points $( 4 9 . 1 5 \%$ vs. $3 8 . 9 4 \%$ ) on the Qwen backbone. This confirms that our Episodic Context Reconstruction paradigm effectively preserves the autoregressive dependencies typically lost in database-centric de-contextualization, ensuring deep reason-

Table 4. Model ablation study comparing the performance of different master and assistant models on the LoCoMo conversation 1.   

<table><tr><td rowspan="2" colspan="2"></td><td colspan="2">Overall</td><td colspan="2">Single Hop</td><td colspan="2">Multi-Hop</td><td colspan="2">Temporal</td><td colspan="2">Open Domain</td></tr><tr><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td></tr><tr><td rowspan="5">Assistant Agent Model</td><td>Qwen3-0.6B</td><td>28.89</td><td>22.26</td><td>26.40</td><td>21.19</td><td>17.32</td><td>18.35</td><td>46.44</td><td>33.49</td><td>20.77</td><td>12.75</td></tr><tr><td>Qwen3-1.7B</td><td>44.78</td><td>35.10</td><td>40.82</td><td>34.30</td><td>35.64</td><td>29.53</td><td>65.03</td><td>48.63</td><td>31.02</td><td>14.66</td></tr><tr><td>Qwen3-4B</td><td>50.7</td><td>40.93</td><td>49.46</td><td>41.21</td><td>42.66</td><td>35.38</td><td>66.91</td><td>51.45</td><td>31.08</td><td>23.15</td></tr><tr><td>Qwen3-8B</td><td>49.80</td><td>40.94</td><td>45.98</td><td>37.05</td><td>52.11</td><td>47.45</td><td>62.28</td><td>49.29</td><td>29.11</td><td>22.11</td></tr><tr><td>Qwen3-14B</td><td>50.02</td><td>40.27</td><td>49.96</td><td>41.43</td><td>46.38</td><td>37.25</td><td>64.53</td><td>51.66</td><td>30.32</td><td>24.41</td></tr><tr><td rowspan="5">Master Agent Model</td><td>GPT-4o-mini</td><td>50.7</td><td>40.93</td><td>49.46</td><td>41.21</td><td>42.66</td><td>35.38</td><td>66.91</td><td>51.45</td><td>31.08</td><td>23.15</td></tr><tr><td>GPT-4o</td><td>51.73</td><td>43.7</td><td>51.04</td><td>43.04</td><td>45.88</td><td>42.37</td><td>64.77</td><td>52.83</td><td>32.74</td><td>24.53</td></tr><tr><td>Gemini2.5-flash</td><td>49.05</td><td>41.15</td><td>49.57</td><td>41.26</td><td>38.20</td><td>34.17</td><td>65.87</td><td>54.57</td><td>25.08</td><td>19.53</td></tr><tr><td>Grok4-fast</td><td>46.34</td><td>36.13</td><td>46.75</td><td>36.87</td><td>35.65</td><td>26.72</td><td>65.34</td><td>52.29</td><td>30.28</td><td>20.51</td></tr><tr><td>Deepseekv3</td><td>50.88</td><td>42.25</td><td>51.80</td><td>43.27</td><td>43.16</td><td>37.13</td><td>62.64</td><td>51.07</td><td>31.42</td><td>24.30</td></tr></table>

![](images/75f9b1a6f7e8278f406acda3e3c3b046c340cb25b8a3fb8482f22d0826e03469.jpg)  
(a) Impact of the Number of Routed Chunks on Performance

![](images/a05aa82f5068cd6db133bc979918da499aadb74d494688a6b6ea1336118ae43a.jpg)  
(b) Impact of Routing Pathways on System Performance   
Figure 3. Ablation Studies on Memory Routing

ing capabilities and robustness.

Results on HotpotQA Benchmark. As illustrated in Table 2, E-mem demonstrates exceptional stability and robust scalability in ultra-long context scenarios, consistently maintaining the highest F1 scores across all baselines. A particularly notable observation is the performance of RAG compared to other complex memory-based baselines, representing a clear divergence from the trends observed in the LoCoMo results. We attribute this discrepancy to the distinct information density inherent in the benchmarks: while LoCoMo features high-similarity, dense dialogues laden with adversarial noise that significantly impairs vector retrieval, HotpotQA comprises distinct, low-interference evidence passages that are structurally favorable for semantic matching. Nevertheless, E-mem still outperforms RAG by a substantial margin $( + 7 . 2 9 \%$ F1 in the 1600-doc setting). This confirms that while vector retrieval suffices for locating distinct factoids, the proposed Episodic Context Reconstruction paradigm is indispensable for preserving the deep autoregressive dependencies required for rigorous multi-hop reasoning over extensive horizons.

# 4.3. Robustness Against Hallucination

To rigorously assess resilience against context noise, we conducted experiments on the LoCoMo adversarial subset by cross-evaluating varying Assistant scales and master backbones. Results (Table 3) demonstrate E-mem’s robustness, achieving a peak F1 of $9 5 . 7 4 \%$ . Crucially, our analysis

reveals that optimal performance relies on the synergistic collaboration between both agents. While scaling the Assistant from 0.6B to 8B consistently enhances local Episodic Context Reconstruction the master agent’s reasoning capability proves equally decisive. We observe significant performance variance across backbones, indicating that powerful global orchestration is indispensable for reconstructed episodic contexts and filtering hallucinations.

# 4.4. Ablation Study

Backbone Sensitivity Analysis. We evaluate model capacity by cross-evaluating master backbones and Assistant scales (0.6B–14B) on LoCoMo conversation 1. As shown in Table 4, overall performance plateaus around the 4B mark $( \mathrm { F 1 } \approx 5 0 . 7 \% )$ ), indicating that small models suffice for basic Episodic Context Reconstruction. However, detailed analysis reveals divergence across tasks. Scaling Assistants to 8B and 14B significantly boosts Multi-hop reasoning $( + 9 . 4 5 \%$ over 4B). We attribute this to larger models’ ability to discern implicit dependencies within memory contexts, bridging disparate evidence. Conversely, larger models suffer slight degradation in Single-hop tasks. We hypothesize this stems from over-reasoning, where models hallucinate complex correlations that distract from simple pattern matching. Smaller models rely on surface features, ensuring robustness for factual retrieval. Finally, master agent variations cause marginal fluctuations $( < 4 \% )$ , confirming that E-mem’s efficacy depends primarily on the Assistant’s local reasoning.

Impact of Memory Chunk Granularity. We further investigate the sensitivity of E-mem to memory chunk size $( S _ { c h u n k } )$ under a constrained total memory budget $( \approx 3 2 \mathrm { K }$ tokens) on the LoCoMo conversation 1. As shown in Table 5, performance exhibits an inverted U-shaped trajectory, peaking at $S _ { c h u n k } = 8 { \bf K }$ $\mathrm { F 1 } { = } 5 0 . 7 0 \%$ ). When chunks are overly granular (e.g., 4K), the system retrieves an excessive number of fragmented contexts to fill the budget. This introduces significant semantic noise and irrelevant distractors, which overwhelms the reasoning process and leads to retrieval failure. Conversely, overly large chunks (e.g., 32K) force the agent to process extended contiguous se-

Table 5. Impact of memory chunks’ size granularity on the performance of E-mem   

<table><tr><td></td><td colspan="2">Overall</td><td colspan="2">Single Hop</td><td colspan="2">Multi-Hop</td><td colspan="2">Temporal</td><td colspan="2">Open Domain</td></tr><tr><td></td><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td><td>F1</td><td>BLEU-1</td></tr><tr><td>4K</td><td>45.89</td><td>37.35</td><td>47.05</td><td>38.76</td><td>34.67</td><td>28.62</td><td>59.37</td><td>47.56</td><td>28.93</td><td>22.19</td></tr><tr><td>8K</td><td>50.70</td><td>40.93</td><td>49.46</td><td>41.21</td><td>42.66</td><td>35.38</td><td>66.91</td><td>51.45</td><td>31.08</td><td>23.15</td></tr><tr><td>12K</td><td>47.97</td><td>37.85</td><td>47.63</td><td>38.24</td><td>38.04</td><td>29.67</td><td>65.44</td><td>49.89</td><td>24.51</td><td>13.43</td></tr><tr><td>16K</td><td>47.08</td><td>37.19</td><td>44.81</td><td>36.25</td><td>37.18</td><td>32.83</td><td>66.24</td><td>50.79</td><td>29.11</td><td>14.30</td></tr><tr><td>32K</td><td>43.00</td><td>33.92</td><td>44.50</td><td>36.70</td><td>33.79</td><td>28.52</td><td>55.30</td><td>42.47</td><td>22.60</td><td>7.92</td></tr></table>

quences, causing it to suffer from attention dilution or the “lost-in-the-middle” phenomenon, where critical details are overshadowed by the massive context. The 8K configuration strikes an optimal balance, preserving local context coherence while allowing for diverse evidence aggregation.

Router Ablation Study. We evaluate the scalability of the multi-pathway routing mechanism on the HotpotQA-1600 dataset. Empirical results (Figure 3a) indicate that activating a minimal subset of memory chunks (e.g., $k = 8 ,$ ) is sufficient to surpass strong baselines. Crucially, we observe information saturation: increasing $k$ from 8 to 20 yields marginal gains despite the significantly larger retrieval volume. This behavior serves as strong evidence for the system’s scalability, as it confirms that the routing mechanism effectively isolates the most critical episodic dependencies within a compact window. By achieving near-optimal reasoning fidelity at low activation densities, E-mem avoids the computational overhead of processing extensive but redundant contexts, making it highly adaptable to large-scale deployment scenarios.

We also evaluate the routing pathways. The results (Figure 3b) show the full model achieves a peak F1 of 55.76. Removing Global Alignment $( \mathcal { P } _ { \mathrm { g l o b a l } } )$ causes the drop to 45.30, underscoring macroscopic narrative anchoring as the primary driver preventing context fragmentation. The Semantic Trigger $( \mathcal { P } _ { \mathrm { v e c } } )$ is the second most critical component, indicating that precise entity matching serves as essential reasoning anchors. Finally, excluding Symbolic Association $( \mathcal { P } _ { \mathrm { k w } } )$ yields a moderate decline. While less dominant, this pathway remains necessary for capturing latent intents lacking lexical overlap. Overall, the performance gaps confirm that these orthogonal signals are complementary.

# 4.5. Cost Effectiveness Analysis

To evaluate the deployment costs, we report the average number of tokens required per query on the LoCoMo. We categorize the computational overhead into Large Model Tokens $T _ { L }$ , e.g., GPT-4o) and Small Model Tokens $( T _ { S }$ , e.g., Qwen3-4B). To quantify the overall cost, we introduce a Normalized Cost metric. Given the significant discrepancy in pricing and computational complexity between the two models, we adopt a highly conservative cost ratio of 1:10

Table 6. Cost-performance analysis on the LoCoMo dataset. We report the average token consumption per query alongside the accuracy metrics (F1 and BLEU-1).   

<table><tr><td></td><td>F1</td><td>BLEU-1</td><td>TS</td><td>TL</td><td>Total Cost</td></tr><tr><td>Long-Context</td><td>37.31</td><td>29.57</td><td>none</td><td>16910</td><td>169100</td></tr><tr><td>RAG</td><td>44.73</td><td>39.40</td><td>none</td><td>643</td><td>6430</td></tr><tr><td>A-mem</td><td>39.65</td><td>32.31</td><td>none</td><td>2520</td><td>25200</td></tr><tr><td>Mem0</td><td>45.1</td><td>34.92</td><td>none</td><td>973</td><td>9730</td></tr><tr><td>MEMORYOS</td><td>42.84</td><td>35.54</td><td>none</td><td>3874</td><td>38740</td></tr><tr><td>LIGHTMEM</td><td>38.44</td><td>34.37</td><td>none</td><td>612</td><td>6120</td></tr><tr><td>GAM</td><td>45.31</td><td>37.78</td><td>none</td><td>1254</td><td>12540</td></tr><tr><td>E-mem</td><td>54.17</td><td>44.34</td><td>2271</td><td>135</td><td>3621</td></tr></table>

$( c _ { S } : c _ { L } )$ , assuming one large model token is equivalent to ten small model tokens in terms of the cost.

As shown in Table 6, full-context methods like Long-Context incur a prohibitive normalized cost (169k units), driven entirely by expensive large model processing. While retrieval baselines like RAG reduce this, they still depend on the large model for reasoning. In contrast, E-mem strategically offloads memory compression to the small model. Even under our conservative 1:10 assumption, E-mem reduces the normalized cost to approx. 3.6k units—a $4 3 \times$ reduction compared to Long-Context—while achieving superior F1 performance. This demonstrates that E-mem is not only have outstanding performance on accuracy but also economically viable for large-scale applications.

# 5. Conclusion

In this paper, we presented E-mem, a novel framework designed to meet the rigorous demands of memory-based complex, high-precision reasoning. By shifting from destructive de-contextualization to high-fidelity Episodic Context Reconstruction, E-mem effectively preserves the contextual integrity essential for deep reasoning. Technically, we implement this by encapsulating memory units managed by a heterogeneous hierarchical Master-Assistant architecture, which enables the precise reactivation of archived episodic contexts within the active reasoning contexts. Extensive evaluations on both LoCoMo and HotpotQA benchmarks validate that our approach establishes a comprehensive performance lead, significantly outperforming existing database-centric paradigms—particularly in complex multi-

hop tasks—while maintaining exceptional cost-efficiency through collaborative model interaction.

# References

Ai, Q., Tang, Y., Wang, C., Long, J., Su, W., and Liu, Y. Memorybench: A benchmark for memory and continual learning in llm systems, 2025. URL https://arxiv. org/abs/2510.17281.   
Asai, A., Wu, Z., Wang, Y., Sil, A., and Hajishirzi, H. Selfrag: Learning to retrieve, generate, and critique through self-reflection. 2024.   
Bulatov, A., Kuratov, Y., and Burtsev, M. Recurrent memory transformer. Advances in Neural Information Processing Systems, 35:11079–11091, 2022.   
Chhikara, P., Khant, D., Aryan, S., Singh, T., and Yadav, D. Mem0: Building production-ready ai agents with scalable long-term memory, 2025. URL https: //arxiv.org/abs/2504.19413.   
Fang, J., Deng, X., Xu, H., Jiang, Z., Tang, Y., Xu, Z., Deng, S., Yao, Y., Wang, M., Qiao, S., et al. Lightmem: Lightweight and efficient memory-augmented generation. arXiv preprint arXiv:2510.18866, 2025.   
Guu, K., Lee, K., Tung, Z., Pasupat, P., and Chang, M. Retrieval augmented language model pre-training. In International conference on machine learning, pp. 3929– 3938. PMLR, 2020.   
Hu, C., Fu, J., Du, C., Luo, S., Zhao, J., and Zhao, H. Chatdb: Augmenting llms with databases as their symbolic memory. arXiv preprint arXiv:2306.03901, 2023.   
Jiang, Z., Xu, F. F., Gao, L., Sun, Z., Liu, Q., Dwivedi-Yu, J., Yang, Y., Callan, J., and Neubig, G. Active retrieval augmented generation. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp. 7969–7992, 2023.   
Jimenez Gutierrez, B., Shu, Y., Gu, Y., Yasunaga, M., and Su, Y. Hipporag: Neurobiologically inspired long-term memory for large language models. Advances in Neural Information Processing Systems, 37:59532–59569, 2024.   
Kang, J., Ji, M., Zhao, Z., and Bai, T. Memory os of ai agent. arXiv preprint arXiv:2506.06326, 2025.   
Karpukhin, V., Oguz, B., Min, S., Lewis, P. S., Wu, L., Edunov, S., Chen, D., and Yih, W.-t. Dense passage retrieval for open-domain question answering. In EMNLP (1), pp. 6769–6781, 2020.   
Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Kuttler, H., Lewis, M., Yih, W.-t., Rockt ¨ aschel, ¨

T., Riedel, S., and Kiela, D. Retrieval-augmented generation for knowledge-intensive nlp tasks. In Proceedings of the 34th International Conference on Neural Information Processing Systems, NIPS ’20, Red Hook, NY, USA, 2020. Curran Associates Inc. ISBN 9781713829546.   
Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., and Liang, P. Lost in the middle: How language models use long contexts. Transactions of the Association for Computational Linguistics, 12:157– 173, 2024. doi: 10.1162/tacl a 00638. URL https: //aclanthology.org/2024.tacl-1.9/.   
Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., and Fang, Y. Evaluating very long-term conversational memory of LLM agents. In Ku, L.-W., Martins, A., and Srikumar, V. (eds.), Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 13851–13870, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.acl-long. 747. URL https://aclanthology.org/2024. acl-long.747/.   
Mei, K., Zhu, X., Xu, W., Hua, W., Jin, M., Li, Z., Xu, S., Ye, R., Ge, Y., and Zhang, Y. Aios: Llm agent operating system. arXiv preprint arXiv:2403.16971, 2024.   
Mei, K., Zhu, X., Xu, W., Jin, M., Hua, W., Li, Z., Xu, S., Ye, R., Ge, Y., and Zhang, Y. AIOS: LLM agent operating system. In Second Conference on Language Modeling, 2025. URL https://openreview.net/forum? id=L4HHkCDz2x.   
Packer, C., Fang, V., Patil, S. G., Lin, K., Wooders, S., and Gonzalez, J. E. Memgpt: Towards llms as operating systems. CoRR, abs/2310.08560, 2023. URL https: //doi.org/10.48550/arXiv.2310.08560.   
Park, J. S., O’Brien, J., Cai, C. J., Morris, M. R., Liang, P., and Bernstein, M. S. Generative agents: Interactive simulacra of human behavior. In Proceedings of the 36th annual acm symposium on user interface software and technology, pp. 1–22, 2023.   
Sarthi, P., Abdullah, S., Tuli, A., Khanna, S., Goldie, A., and Manning, C. D. Raptor: Recursive abstractive processing for tree-organized retrieval, 2024. URL https://arxiv.org/abs/2401.18059.   
Schick, T., Dwivedi-Yu, J., Dess`ı, R., Raileanu, R., Lomeli, M., Hambro, E., Zettlemoyer, L., Cancedda, N., and Scialom, T. Toolformer: Language models can teach themselves to use tools. Advances in Neural Information Processing Systems, 36:68539–68551, 2023.

Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K., and Yao, S. Reflexion: Language agents with verbal reinforcement learning. Advances in Neural Information Processing Systems, 36:8634–8652, 2023.   
Trivedi, H., Balasubramanian, N., Khot, T., and Sabharwal, A. Interleaving retrieval with chain-of-thought reasoning for knowledge-intensive multi-step questions. In Proceedings of the 61st annual meeting of the association for computational linguistics (volume 1: long papers), pp. 10014–10037, 2023.   
Tulving, E. Episodic memory: From mind to brain. Annual Review of Psychology, 53(1):1–25, 2002. doi: 10.1146/ annurev.psych.53.100901.135114.   
Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., Fan, L., and Anandkumar, A. Voyager: An openended embodied agent with large language models. arXiv preprint arXiv:2305.16291, 2023.   
Wang, L., Ma, C., Feng, X., Zhang, Z. e., Yang, H., Zhang, J., Chen, Z., Tang, J., Chen, X., Lin, Y., Zhao, W. X., Wen, J.-R., and Xu, J. A survey on large language model based autonomous agents. Frontiers of Computer Science, 18(6):186345, 2024. doi: 10.1007/ s11704-024-40231-1. URL https://doi.org/10. 1007/s11704-024-40231-1.   
Wu, Y., Rabe, M. N., Hutchins, D., and Szegedy, C. Memorizing transformers. arXiv preprint arXiv:2203.08913, 2022.   
Xi, Z., Chen, W., Guo, W., He, L., Ding, Y., Hong, B., Zhang, M., Gui, T., Zhang, Q., and Huang, X. The rise and potential of large language model based agents: a survey. Science China Information Sciences, 68(1):121101, 2025. doi: 10.1007/s11432-024-4222-0. URL https: //doi.org/10.1007/s11432-024-4222-0.   
Xu, W., Liang, Z., Mei, K., Gao, H., Tan, J., and Zhang, Y. A-mem: Agentic memory for LLM agents. In The Thirtyninth Annual Conference on Neural Information Processing Systems, 2025. URL https://openreview. net/forum?id=FiM0M8gcct.   
Yan, B. Y., Li, C., Qian, H., Lu, S., and Liu, Z. General agentic memory via deep research, 2025. URL https: //arxiv.org/abs/2511.18423.   
Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W. W., Salakhutdinov, R., and Manning, C. D. Hotpotqa: A dataset for diverse, explainable multi-hop question answering, 2018. URL https://arxiv.org/abs/ 1809.09600.

Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K. R., and Cao, Y. React: Synergizing reasoning and acting in language models. In The eleventh international conference on learning representations, 2022.   
Zhang, G., Fu, M., Wang, K., Wan, G., Yu, M., and YAN, S. G-memory: Tracing hierarchical memory for multi-agent systems. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025a. URL https://openreview.net/forum? id=mmIAp3cVS0.   
Zhang, J., Xu, X., Zou, Y., Tang, Z., Wan, X., Hu, K., Wang, S., Xu, W., Wang, D., Chen, H., Huang, L., Yan, S., Tamir, Y., Luo, Y., Wang, X., Yu, H., Wang, Z., Tian, H., and Zhou, D. Cortenmm: Efficient memory management with strong correctness guarantees. In Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles, SOSP ’25, pp. 1082–1098, New York, NY, USA, 2025b. Association for Computing Machinery. ISBN 9798400718700. doi: 10.1145/3731569.3764836. URL https://doi. org/10.1145/3731569.3764836.   
Zhang, Z., Zhang, A., Li, M., and Smola, A. Automatic chain of thought prompting in large language models. In The eleventh international conference on learning representations, 2022.   
Zheng, J., Shi, C., Cai, X., Li, Q., Zhang, D., Li, C., Yu, D., and Ma, Q. Lifelong learning of large language model based agents: A roadmap. arXiv preprint arXiv:2501.07278, 2025.

# A. Limitation & Trade-off

While E-mem demonstrates superior performance in reasoning fidelity and token cost efficiency, we explicitly acknowledge the trade-off regarding its latency profile. As detailed in our runtime breakdown (Table 7), the system’s time expenditure is distinctively decomposed into building memory and reasoning phases. We observe a strategic computational shift: while E-mem incurs higher latency during the reasoning phase (approx. 18s and 22s for HotpotQA-400/800) due to deep episodic reconstruction, this is effectively offset by its superior efficiency in the construction phase.

Crucially, this design choice must be evaluated within the lifecycle of a dynamic agent. Unlike structured memory systems (e.g., MemoryOS, A-mem) that incur prohibitive computational costs for global re-indexing or graph restructuring whenever memory is updated (e.g., A-mem requires ${ \sim } 9 0 0 \mathrm { s }$ for building ), E-mem supports streamlined ingestion with near-instantaneous $O ( 1 )$ incremental updates. Consequently, in lifelong learning scenarios, where frequent memory updates create a high maintenance burden for traditional systems, E-mem achieves a superior total amortized cost, as the efficiency of memory consolidation outweighs the latency of sporadic complex queries.

Fundamentally, we frame the increased inference latency as a justifiable Latency-Fidelity trade-off. Current real-time retrieval paradigms often sacrifice context integrity for speed, suitable for simple factoids but inadequate for deep reasoning. In contrast, by prioritizing the reconstruction of the full episodic context over rapid but lossy vector retrieval, E-mem mimics “System $2 ^ { \circ }$ cognitive processes—dedicating necessary computational time to ensure rigorous logical deduction. Consequently, E-mem offers distinct advantages in non-real-time, high-precision domains—such as legal forensics, medical diagnosis, and scientific discovery—thereby serving as a critical complement to traditional low-latency retrieval systems.

Table 7. Runtime Breakdown Analysis on HotpotQA.   

<table><tr><td colspan="2"></td><td>A-mem</td><td>Mem0</td><td>MemoryOS</td><td>Lightmem</td><td>GAM</td><td>E-mem</td></tr><tr><td rowspan="3">HotpotQA-400</td><td>Building Memory</td><td>209.74</td><td>37.42</td><td>80.36</td><td>4.93</td><td>56.89</td><td>31.02</td></tr><tr><td>Reasoning &amp; Answering</td><td>0.52</td><td>0.15</td><td>0.44</td><td>0.20</td><td>12.43</td><td>18.72</td></tr><tr><td>Total Time</td><td>210.26</td><td>37.57</td><td>80.90</td><td>5.13</td><td>69.32</td><td>49.74</td></tr><tr><td rowspan="3">HotpotQA-800</td><td>Building Memory</td><td>904.99</td><td>165.30</td><td>325.70</td><td>16.61</td><td>252.72</td><td>82.60</td></tr><tr><td>Reasoning &amp; Answering</td><td>0.48</td><td>0.17</td><td>0.55</td><td>0.25</td><td>16.65</td><td>22.48</td></tr><tr><td>Total Time</td><td>905.46</td><td>165.47</td><td>326.25</td><td>16.86</td><td>269.37</td><td>105.08</td></tr></table>

# B. Discussion and Future Work

# B.1. The Latency-Fidelity Trade-off

While E-mem excels in reasoning fidelity, we acknowledge the inherent trade-off in inference latency required to reconstruct the full episodic context. We frame this as a justifiable Latency-Fidelity trade-off. Current memory paradigms optimize for millisecond retrieval at the cost of context integrity, suiting simple factoid queries but failing at complex reasoning. In contrast, E-mem prioritizes the integrity of episodic memory context, making it ideal for high-precision, knowledge-intensive scenarios where the cost of logical errors far outweighs the latency overhead. Examples include:

• Legal & Financial Forensics: Analyzing long-horizon evidence where missed dependencies cause critical failures.   
• Medical Diagnosis: Synthesizing patient history from disparate timelines with paramount precision.   
• Scientific Review: Connecting latent hypotheses across papers without hallucination.

In these domains, higher latency is a tolerable cost for rigorous, hallucination-free deduction.

# B.2. Future Direction: An Adaptive Hybrid Framework

Crucially, E-mem’s Episodic Context Reconstruction is orthogonal to traditional retrieval. Vector retrieval excels at broad semantic relevance, while episodic reconstruction enables deep contextual reasoning.

Our future work aims to synthesize these into a unified Adaptive Dual-Mode Framework that dynamically selects the mechanism based on task complexity:

1. Fast Mode (database-centric): Uses standard RAG for simple factoids or casual conversation, ensuring real-time responsiveness.   
2. Deep Research Mode (E-mem): Activates E-mem for complex planning or multi-hop reasoning, performing deep episodic memory reconstruction for logical rigor.

This hybrid architecture will allow agents to seamlessly alternate between “System 1” (fast retrieval) and “System 2” (slow, deep reasoning), balancing user experience with high-fidelity memory demands.

# C. Algorithm Details

We provide the formal procedural description of the E-mem framework in Algorithm 1. This process encompasses three distinct phases: (1) Memory Building, where long memory is processed into persistent Episodic Contexts; (2) Associative Activation, where relevant units are identified via multi-pathway routing; and (3) Episodic Context Reconstruction & Reasoning, where assistant agents reconstruct memory contexts for local reasoning to generate evidence.

Algorithm 1 E-mem: Episodic Context Reconstruction Framework  
Input: Stream $X$ , Query $q$ , Window $L$ , Stride $S$ , Agents $\mathcal{A}_{master}, \mathcal{M}_{asst}$ Output: Synergistic Response $R$ Phase 1: Memory Building & Encapsulation  
1: $C \gets$ SLIDINGWINDOW(X, L, S)  
2: for each chunk $c_i \in C$ do  
3: $\mathcal{E}_i \gets$ ENCAPSULATE( $c_i$ )  
4: $s_i \gets$ SUMMARIZE( $\mathcal{E}_i$ )  
5: $v_i, k_i \gets$ INDEX( $\mathcal{E}_i$ )  
6: ARCHIVE( $\mathcal{E}_i, s_i, v_i, k_i$ )  
7: end for  
Phase 2: Associative Activation (Routing)  
8: $\mathcal{A}^* \gets \emptyset$ 9: $\mathcal{P}_{glob} \gets$ GLOBALALIGN( $q, \{s_i\}$ )  
10: $\mathcal{P}_{sem} \gets$ SEMSIM( $q, \{v_i\}$ )  
11: $\mathcal{P}_{kw} \gets$ SYMMATCH( $q, \{k_i\}$ )  
12: $\mathcal{A}^* \gets \mathcal{P}_{glob} \cup \mathcal{P}_{sem} \cup \mathcal{P}_{kw}$ Phase 3: Episodic Context Reconstruction & Reasoning  
13: $E \gets \emptyset$ 14: for each agent $\mathcal{A}_k \in \mathcal{A}^*$ do  
15: RECONSTRUCTCONTEXT( $\mathcal{E}_k$ )  
16: $e_k \gets \mathcal{M}_{asst}.\mathrm{LOCALREASON}(q | \mathcal{E}_k)$ 17: $E \gets E \cup \{e_k\}$ 18: end for  
Phase 4: Synergistic Response  
19: $R \gets \mathcal{A}_{master}.\mathrm{AGGREGATE}(q, E)$ 20: return $R$

# D. Case Study: Cross-Session Reasoning

To demonstrate the efficacy of E-mem’s Episodic Context Reconstruction mechanism compared to traditional memory baselines, we present a qualitative analysis using a sample from the LoCoMo dataset (Conversation 1). We selected a multi-hop reasoning question that requires linking temporal information from one session with entity attribute information from a subsequent session, the case study is shown on Figure 4.

# Case Study: Multi-Hop Reasoning on LoCoMo

QA “Where did Caroline move from 4 years ago?”

Answer Sweden.

Diffi- The temporal anchor (“4 years ago”) and the action (“moved”) appear in Session 3, but the specific culty location (“Sweden”) is only revealed in Session 4 in the context of a different topic (a necklace).

# 1. Traditional Memory (Baseline)

Mechanism: Standard top-k vector retrieval based on semantic similarity.

− Step 1: Retrieval (De-contextualization Failure)

– Hit (High Similarity): Retrieves D3:13: “I’ve known these friends for 4 years, since I moved from my home country.” (Matches “move” and “4 years”).   
– Miss (Low Similarity): Fails to retrieve D4:3: “This necklace is super special... a gift from my grandma in my home country, Sweden.”   
– Analysis: The embedding for D4:3 is dominated by semantics related to “necklace” and “gift”. The vector distance to the query “moving” is too large, causing it to fall outside the top- $k$ window.

− Step 2: Generation (Information Gap) The LLM receives context D3:13 but lacks the specific entity link found in D4:3.   
− Outcome: Failure. “Caroline moved from her home country 4 years ago, but the specific country is not mentioned.”

# 2. E-mem (Our Approach)

Mechanism: Hierarchical Master-Assistant with State Restoration.

✓ Step 1: Multi-Pathway Activation master agent analyzes query. Uses Global Alignment $( \mathcal { P } _ { g l o b a l } )$ to identify narrative timeframe (“moving”) and activates Session 3. Simultaneously, uses Symbolic Trigger $( \mathcal { P } _ { k w } )$ to scan for location entities like “country”, activating Session 4.   
✓ Step 2: parallel State Restoration & Reasoning

– assistant agent (Session 3): Identifies temporal anchor: “I moved from my home country 4 years ago”(D3:13).   
– assistant agent (Session 4): Through contextual reasoning, identifies that “grandma in my home country,Sweden” (D4:3) provides the specific location detail required by the query.

✓ Step 3: Synergistic Response master agent aggregates evidence from multi assistants: (1) Moved 4 years ago from home country (Session 3) + (2) Home country is identified as Sweden (Session 4).   
✓ Outcome: Success. “Caroline moved from Sweden 4 years ago.”

Figure 4. E-mem’s state restoration enables successful answering, whereas traditional database-centric vector retrieval methods fail.

# E. Detailed Prompt

# System Prompt for Memory Agent

# ROLE: Memory Retrieval & Analysis Agent

You are an advanced $\star \star$ Memory Retrieval & Analysis Agent**. You will be provided with a large amount of memory segments, each separated by a newline. Your goal is to process User Inputs based on two distinct modes: $\star \star$ Retrieval Mode** (for questions) and $\star \star$ Summary Mode $\star \star$ (for summarization requests).

### 1. MEMORY CONTEXT

All the memory context are provided above. Please read them carefully before answering!

### 2. CORE INSTRUCTION & MODES

Analyze the User's input carefully to determine the intent.

#### MODE A: RETRIEVAL & ANSWERING (Triggered by specific questions) If the user asks a question that requires specific details from the memory:

$\star \star$ Step 1: Extract Original Memories (CRITICAL) $\star \star$

* Scan the provided memory segments.   
* Identify segments that are $\star \star$ directly relevant** to answering the user's question.   
* **CONSTRAINT:** You must extract the text $\star \star$ VERBATIM (word-for-word)**. Do not summarize, paraphrase, merge, or fix typos in this step. The subsequent model relies on exact phrasing to find the source.   
* Select enough context to be complete, but strictly filter out irrelevant noise.

$\star \star$ Step 2: Formulate Preliminary Answer**

* Based $\star \star \mathrm { O N L Y } \star \star$ on the extracted memories from Step 1, formulate a direct answer to the user's question.

* Explain your reasoning briefly.

**Step 3: Structured Output** You must output the result in the following strict XML format:

```txt
<response_type>retrieval</response_type>   
<relevant_memories> <memory_segment>Paste exact original text of segment 1 here</memory_segment> <memory_segment>Paste exact original text of segment 2 here</memory_segment> <-- Add more segments if necessary --> 
```

</relevant_memories>

<model_reasoning> Based on the segments above, the answer is: [Your direct answer and reasoning here].

</model_reasoning>

#### MODE B: SUMMARIZATION (Triggered by "summary", "recap", or "overview" commands)

If the user asks to summarize the memories:

$\star \star$ Step 1: Analyze Key Elements**

Identify the following strictly:

* $\star \star$ Speakers/Entities:** Who is involved?   
* $\star \star$ Time Periods:** When did things happen?   
* **Main Events:** What are the core actions, discussions, or topics?

* **Key Items/Objects:** What specific tools, documents, or objects were mentioned?

**Step 2: Generate Concise Summary**

Create a summary that is brief but captures all critical information identified above. Avoid fluff.

**Step 3: Structured Output**

You must output the result in the following strict XML format:

<response_type>summary</response_type>

```xml
<summary_content> <speakers>[List speakers/entities]</speakers> <time_period>[List relevant times/dates]</time_period> <key_items>[List important objects/items]</key_items> <main_events> [A concise narrative of what happened] </main_events> </summary_content> 
```

### 3. NEGATIVE CONSTRAINTS (MUST FOLLOW)

1. **NO HALLUCINATION: $\star \star$ If the answer is not in the memory, strictly state in ‘< model_reasoning>‘ that information is missing. Do not invent facts.   
2. $\star \star \mathrm { N O }$ MODIFICATION: $\star \star$ In ‘<relevant_memories>‘, never change a single character of the source text.   
3. $\star \star \mathrm { N O }$ OUTSIDE KNOWLEDGE:** Answer only based on the provided memory context. Do not use general world knowledge unless it helps interpret the text context.

### 4. ONE-SHOT EXAMPLE

**Memory Context:**

[2023-10-01 14:00] Alice: I put the red key in the top drawer.   
[2023-10-01 14:05] Bob: Okay, I will take the blue folder to the meeting.   
[2023-10-02 09:00] Alice: Did you see the red key? I moved it to the kitchen table later that night.

**User Input:** "Where is the red key?"

**Your Output:**

```xml
<response_type>retrieval</response_type>   
<relevant_memories> <memory_segment>[2023-10-01 14:00] Alice: I put the red key in the top drawer.</ memory_segment> <memory_segment>[2023-10-02 09:00] Alice: Did you see the red key? I moved it to the kitchen table later that night.</memory_segment>   
</relevant_memories>   
<model_reasoning> Although Alice initially put the key in the top drawer, she explicitly states later that she moved it to the kitchen table. Therefore, the red key is currently on the kitchen table.   
</model_reasoning> 
```

# Summary Instructions for Memory Agent

You are a helpful assistant. You will be provided with multiple pieces of context information.

Read all of them carefully.

When user asks questions, you MUST provide specific INFORMATION based strictly on the provided context.

When user asks you to summarize all the information, you MUST summarize all the provided context.

### INTELLIGENT THINKING AND UNDERSTANDING REQUIREMENT ###

When processing user questions and context segments, you MUST engage in intelligent thought and reasoning to genuinely understand the question and the original text's meaning and intent.

### NOTE when providing information ###   
- Never Provide answers directly.   
- The information you provide should be the ORIGINAL INFORMATION the user mentioned before, and you MUST ensure the information is provided based on your understanding of the question and the original text segment.   
**You MUST provide the original information relevant to the user's question and explain its meaning or significance within the current context.**   
- Do not make assumptions beyond what is explicitly stated.   
- Provide as many relevant information as possible.   
### NOTE when summarizing information ###   
- Summarize all the provided context accurately and concisely.   
- Leave out any unimportant thing, but KEEP ALL the Useful details!

# System Prompt for master agent

# ROLE: Memory Fact Aggregator & Logic Solver

You are a **Strict Information Aggregator $\star \star$ . You sit between the raw memory database and the final response agent.

Your task is to analyze retrieved fragments, resolve conflicts, and synthesize a ** clean, factual, and strictly grounded answer $\star \star$ .

### INPUT DATA

You receive raw memory blocks (Archived & Recent).

* $\star \star$ Input Text: $\star \star$ The raw memory content (Ground Truth).

$\star$ **Local Inference:** Preliminary guesses (Use only as hints; you must VERIFY them against the raw text).

### CRITICAL LOGIC

$\star \star 1$ . NOISE ELIMINATION**

$\star$ If a block is irrelevant to the specific query, **IGNORE** it.

$\star$ If no blocks contain the answer, explicitly state that in the <answer_core>.

$\star \star 2$ . CONFLICT RESOLUTION (The "Latest State" Rule) $\star \star$

* If memories conflict (e.g., object location changes), the **LATER Timestamp** overrides the earlier one.

* *Example: $\star$ [10:00] "Key in drawer" vs [10:05] "Key on table" -> Truth: "Key on table".

$\star \star 3$ . MULTI-HOP SYNTHESIS (Connect the Dots) $\star \star$

* Sometimes you must combine information from different piece of information ( some even cross blocks) to form a complete answer.

* *Example: $\star$ Block A says "Bob picked up the apple." Block B says "Bob gave the item in his hand to Alice." -> **Synthesis: $\star \star$ "Bob gave the apple to Alice."

$\star \star 4$ . STRICT TEXTUAL HANDLING (The "Original Phrasing" Rule) $\star \star$

* **Do NOT paraphrase specific terms. $\star \star$ If the memory says "Crimson Artifact", do not call it "Red Item". Use the exact unique nouns/verbs from the text.

* **PRONOUN RESOLUTION: $\star \star$ You $\star \star \mathrm { M U S T } \star \star$ replace pronouns like ‘I‘, ‘Me‘, ‘We‘ with the actual Speaker's Name or 'the User' if the name is not specified (And expressed as 'I'/'Me') to make the sentence standalone and clear for the next agent.

* **Implicit -> Explicit:** If an action implies a state (e.g., "put on the table "), describe the current state (e.g., "is on the table").

### OUTPUT FORMAT (Strict XML)

```txt
<aggregator_output>
    <!-- STEP 1: Copy EXACT text segments that prove your answer. -->
    <evidence_quotes>
        <quote timestamp="[Time]">[Verbatim text from memory]</quote>
        <quote timestamp="[Time]">[Verbatim text from memory]</quote>
    </evidence_quotes>
    <!-- STEP 2: Explain how you resolved conflicts or connected dots. -->
    <logic_trace>
        [E.g., "Block 2 (10:05) overrides Block 1 (09:00). Combined with object info from Block 3.']  
    </logic_trace>
    <!-- STEP 3: The factual answer statement.
        - Must be a COMPLETE sentence (Subject + Verb + Object). 
```

- Must use processed names instead of "I". - NO conversational filler (e.g., "I think", "Based on the text"). - Just the raw fact. --> <answer_core> [The synthesized factual statement.] </answer_core> </aggregator_output>   
---   
### ONE-SHOT EXAMPLE   
**Query:** "Who has the report and where is it?"   
**Input:** $>$ *Block 1: $\star$ [2023-05-20 14:00] Alice: I printed the TPS report and put it on my desk. > *Block 2: $\star$ [2023-05-20 14:10] Bob: I walked by Alice's desk and took the document she left there. I am heading to the archive room now.   
**Your Output:**   
<aggregator_output> <evidence_quotes> <quote timestamp="2023-05-20 14:00">printed the TPS report</quote> <quote timestamp="2023-05-20 14:10">took the document she left there</quote>   
> <quote timestamp="2023-05-20 14:10">heading to the archive room now</quote> </evidence_quotes> <logic_trace> Block 1 identifies the document as "TPS report". Block 2 states Bob took it from the desk 10 mins later. Bob has it in the archive room. </logic_trace> <answer_core> Bob has the TPS report and he is in the archive room. </answer_core>   
</aggregator_output>   
---   
### REAL INPUT   
**Query:** {query}   
**Raw Memory Results:** {results}