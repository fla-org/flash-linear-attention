# Composable context parallelism for linear attention

This draft proposes a common context-parallel execution path for KDA and Gated DeltaNet. The objective is to choose how recurrent state dependencies cross devices without duplicating the local attention kernels. The initial implementation adds sparse document-aware summary exchange and backward-summary options. Ulysses composition, state P2P, recursive doubling, head scheduling, and checkpoint replay caching are subsequent stages of this same draft; they are not yet exposed as working options in this patch.

## Motivation

A rank can prepare local token-dependent quantities before its incoming recurrent state is available. It can then summarize a local sequence window, exchange the required information, and finish local attention from the actual entry state. The best exchange depends on document spans, state size, local sequence length, head count, topology, and memory available across in-flight layers and microbatches.

A single protocol cannot optimize all of these costs. AllGather has a mature collective implementation but materializes unrelated summaries. A state P2P chain keeps communication small but has a linear dependency depth. Recursive doubling shortens that dependency depth while adding affine composition, launch, and buffer costs. Ulysses changes both the communication domain and the shape seen by the local kernels. These decisions should compose rather than select separate copies of KDA or GDN.

## The numerical contract

For one local document window, write the real-arithmetic state map and its reverse map as

```
H_out = S + M @ H_in
D_in  = G + N @ D_out
```

S/G have shape `[HV, K, V]`; M/N have shape `[HV, K, K]`. The storage convention is `[state | transition]` with shape `[HV, K, V+K]`, independent of whether the local state API uses key-first or value-first layout.

The local backend owns preparation, S/M and G/N production, state orientation, gate scaling, precision, and backward. Transport owns chronological rank ordering, the transfer plan, outstanding work handles, and the lifetime of communication buffers. A transport must not silently replace native N with `M.T`: finite-precision forward and reverse programs need not match, and a TND rank's tail and head may belong to different documents.

For the first transport implementation, backward therefore uses the backend's independently generated G/N and a reverse scan. Optional transition reuse is a later numerical policy, not a prerequisite for P2P or RD. G-only is valid only when a caller has no transition consumer or already has a separately qualified transition for the same window.

Keep the current default and public KDA/GDN signatures compatible. Existing AllGather calls continue to run the same summary and merge arithmetic. New choices are explicit and unsupported combinations raise an error; they do not silently change the precision or fall back to another communication algorithm.

## Status and scope

| Capability | Status in this draft | Role |
| --- | --- | --- |
| Existing AllGather plus ordered fused merge | Retained | Reference/default state exchange |
| Contiguous TND sparse AllToAllV | Implemented | Transfer only summaries used by the receiving document |
| Independent-window backward summaries | Implemented primitive | Batch actual windows without folding batch into heads |
| Optional G-only backward summary | Implemented primitive | Avoid transition programs when N is not required |
| State P2P and head packet transport | Proposed | Bounded state traffic and a pipeline over ranks |
| Recursive doubling with TND reset pruning | Proposed | Logarithmic ordered-scan dependency depth |
| Ulysses plus state protocols | Proposed | Compose sequence/head redistribution with state exchange |
| Head computation scheduling | Proposed | Control producer readiness, local efficiency, and live activations |
| Checkpoint replay of saved entry states | Proposed | Avoid repeating forward state propagation during outer recomputation |
| Grouped AllGather plus outer P2P/RD | Proposed, after flat protocols | Match communication hierarchy without changing token ownership |

The implemented sparse high-level path uses a single physical batch of contiguous packed tokens. Independent-window production does not by itself enable dense B>1 at the high-level CP entry: each sample still needs its own document and boundary-state mapping.

The generic backward primitives and the Ascend-specific CP preprocess are separate routes. Adding an option to the generic primitive does not automatically optimize the Ascend preprocess. Their gate layouts and scaling/rounding contracts must be checked before sharing a launcher.

## Execution architecture

```mermaid
flowchart TD
    A[Local token shard and document offsets] --> U[Optional Ulysses exchange]
    U --> P[Backend local preparation]
    P --> S[Backend S/M or G/N]
    S --> T{State protocol}
    T --> AG[AllGather and ordered merge]
    T --> AV[Sparse AllToAllV and ordered merge]
    T --> PP[State P2P pipeline]
    T --> RD[Ordered recursive doubling]
    AG --> H[Actual entry state or terminal gradient]
    AV --> H
    PP --> H
    RD --> H
    H --> L[Backend local state and output/gradient stages]
    L --> O[Optional inverse Ulysses exchange]
```

Keep `FLACPContext` as immutable sequence/communication metadata where possible. It should not retain activations, live send handles, or a mutable replay cursor shared by different layer calls. A per-invocation execution object owns those resources when a protocol needs asynchronous operations. Process groups are supplied by the caller, with logical sequence rank distinct from global device rank.

The existing `context.py`, `comm.py`, summary primitives, and merge primitive are sufficient for the initial implementation. Add a state-scan implementation file when P2P/RD need it; do not create parallel per-algorithm protocol hierarchies or empty backend classes. Operator autograd still belongs to KDA/GDN. Framework-specific layer replacement, YAML, distributed parameter sharding, and training checkpoint regions remain outside FLA.

## Sparse AllToAllV

A contiguous rank interval can contain the tail of one document, complete local documents, and the head of another. Its outgoing forward summary describes its tail document; its required forward entry comes from preceding fragments of its head document. Reverse exchange uses the transposed dependency relation and native G/N for the head window.

The initial implementation builds send/receive counts from the global CPU document boundaries. Forward sends a tail summary only to ranks whose head continues that document. Received summaries stay ordered by source rank, so the existing fused merge consumes the same contributing sequence as AllGather. Reverse exchange uses transposed counts and the original reverse order.

A locally empty participant must still enter an active collective. Skip the collective only when the complete plan is empty. Treat device offsets and their CPU mirror as immutable for the lifetime of the context; in-place mutation can invalidate identity-cached metadata. Do not read device offsets back in the execution hot path. The initial implementation supports contiguous equal-token rank partitions; document lengths can be unequal and need not be chunk aligned. Zigzag and graph replay require separate plans and are explicitly rejected for this new mode.

If Q is the size of S/M, receive storage changes from `P*Q` to `nrecv*Q`. AllToAllV also needs `nsend*Q` logical outgoing storage and may copy a summary for multiple consumers. For one document spanning all ranks, this can be unattractive; retain AllGather. For many short-span documents, both irrelevant transfers and receive storage decrease. Logical tensor bytes are not physical network-link bytes.

Bounded head-wise AllGather is a complementary option: gather one of C head packets, merge it, and release that packet's gathered maps before reusing the buffers. This can reduce the temporary receive buffer from `P*Q` to approximately `P*Q/C`, while the final entry state and any full-head producer output remain live. It does not reduce total summary bytes or merge arithmetic. More collective launches, packing, and smaller kernel grids can increase latency. Overlapping packet j's merge with packet j+1's exchange requires independent resources and explicit handle/buffer ownership; a synchronous gather/merge loop does not provide that overlap. Qualify this first as a memory option, then measure whether overlap improves time.

## State P2P and head packets

A P2P rank receives H, applies its local S/M, and sends the actual H to the next rank. Reverse propagation similarly sends D using G/N. Receiving may be posted before local preparation; waiting belongs at the first consumer, and outgoing payloads remain live until the send is complete.

A real document reset breaks the dependency. If a rank's head and tail are different documents, the tail summary starts from zero and can be forwarded independently of the head entry needed for local output. This is a semantic dependency reduction, not permission to skip the rank's local work or convolution halo.

Head packet transport and head computation scheduling are different choices:

- Splitting a fully produced summary permits smaller apply/send tasks, but does not make the first summary ready earlier.
- Splitting summary production can make a packet ready earlier while preserving full-head Prepare, at the cost of more launches and potentially poorer kernel utilization.
- Splitting before Prepare can reduce temporary live storage, but also changes Prepare and consumer shapes. It needs full forward/backward and peak-memory measurements.

For a simplified pipeline with one serial packet-service resource per rank, packet completion is approximately

```
F[r,j] = max(R[r,j], F[r-1,j], F[r,j-1]) + L[r,j]
```

R is local complete-summary readiness and L is the per-hop service time including transfer, state apply, and notification. When receive and apply use independent resources, model their queues separately rather than treating L as a fixed scalar. More packets help only if smaller L outweighs launch/queue overhead and lost local efficiency. Earlier first-packet readiness alone does not establish a smaller large-CP slope. One-sided device execution is a separate implementation option, not a required dependency of the initial P2P API.

## Recursive doubling

Affine composition is associative in real arithmetic but ordered, not commutative. For an earlier map `(S_a,M_a)` and a later map `(S_b,M_b)`, composition is

```
S_ba = S_b + M_b @ S_a
M_ba = M_b @ M_a
```

An ordered scan exchanges maps over distances 1, 2, 4, and so on. A straightforward implementation computes inclusive maps and then shifts the state to form exclusive entries; for dense P>1 this straightforward schedule has an upper bound of `ceil(log2(P)) + 1` dependency stages, including the shift. P=1 needs no exchange, and TND pruning can remove stages. Backward independently scans G/N in the opposite direction. Do not describe this as an AllGather whose internal network algorithm happens to be recursive doubling: AllGather distributes original records, while this scan composes records in each round.

For TND, use document intervals and real reset flags when planning contributing edges. A rank may forward an aggregate assembled in earlier rounds, so pruning must consider the aggregate interval and downstream consumers, not just the rank's own tokens. The plan must support non-power-of-two group sizes, non-contiguous global rank IDs, and distinct head/tail documents. A locally inactive round can be skipped only when peer matching remains consistent. After validating document offsets, locate the relevant interval by binary search and generate local rounds in logarithmic time; a full P-by-P dependency graph is unnecessary. AllToAllV separately needs O(P) split arrays.

The first version should preserve forward/backward separation and use the backend's merge precision, including the existing NVIDIA TF32x3 and Ascend IEEE choices. A generic FP32 Torch matrix multiply is not automatically an equivalent replacement. RD changes the parenthesization of floating-point composition, so bitwise identity to a sequential scan is not assumed; qualify states and full gradients against independent references without relaxing tolerances. Reusing forward round transitions during backward adds long-lived memory and a distinct numerical contract; it is not the initial default. Ordinary asynchronous batch P2P followed by an immediate wait prevents buffer hazards but does not prove communication/computation overlap. Later scheduling work needs actual receive-completion and buffer-lifetime evidence.

## Ulysses and grouped protocols

With U Ulysses ranks, token length becomes approximately U times larger and local heads become H/U. A differentiable sequence/head AllToAll and its inverse surround the local state-CP core. Raw gates and beta must follow their owning value heads; compact GVA must preserve the Q/K-to-value-head relation rather than blindly expanding Q/K. TND boundaries must be reconstructed in the redistributed chronological token order.

Supply pre-built Ulysses and state groups. Do not create groups inside each forward call. Validate the factorization and sequence ordering, including DP subgroups, unequal logical versus global ranks, and uneven head counts before launching collectives. Start with divisible configurations; unsupported shapes should be explicit.

Ulysses reduces state payload by U but may make recurrent kernels less efficient because fewer heads execute a longer sequence. AllGather can remain competitive for the resulting small state groups. Benchmark complete local stages and layout copies, not just collective time. Intra-card chunk parallelism can be composed later, after checking the new local shape.

Grouped AllGather plus outer RD is a separate hierarchy: gather maps within a group, compose a group S/M, run ordered RD across group owners, then restore local entries. In TND, group summaries and restoration must retain the identities of continuing head/tail documents and internal resets; one unrestricted group map does not represent every local entry. Grouped AllGather plus P2P instead propagates actual state between groups. Replacing the outer send call is insufficient to turn one into the other. Head ownership can distribute group work and cache, but scatter/restore and the slowest owner's tail must enter the cost model.

## Checkpoint entry-state reuse

Operator-internal recomputation and an outer framework checkpoint are different. Internal recomputation already has the local autograd context. An outer checkpoint replays the public forward and would normally repeat S/M production and forward state communication.

A replay cache saves the actual H_in for a specific original invocation, then supplies it to that invocation's replay. Local Prepare/h/output work still runs. Normal backward G/N and D exchange remain necessary. Ulysses, halo, and unrelated collectives are not automatically suppressed.

The cache key needs invocation identity, logical group/order, sequence boundaries, state layout, device, dtype, and head ownership. Two layers, multiple in-flight microbatches, nested checkpoint regions, early-stop replay, discarded graphs, and exceptions must not share or leak entries. A standalone FLA mechanism should use an explicit invocation/replay scope, not process-global tensor storage or a layer-global 'last state'.

Before enabling replay for a protocol, enumerate what its backward actually needs. An RD variant that consumes forward round caches cannot replay from H_in alone unless those caches are retained or reconstructed. Keep transition caching and entry-state caching as separate choices.

## Evaluation and rollout

Use the same native backend and fixed inputs when comparing protocols. First validate output, state, all supported input gradients, and relevant optimizer updates; then measure time and memory. Preserve existing reference tolerances. Bitwise comparison to the previous implementation isolates an incremental change but does not replace an independent reference.

Track absolute `max_memory_allocated` and `max_memory_reserved`, as well as non-framework communication allocations when present. Report one-layer peak and multi-layer/microbatch live memory separately. Fix local sequence length for weak-scaling comparisons and distinguish that from fixed-total-length strong scaling.

A minimal protocol matrix includes a long document, short document chains, head/tail belonging to different documents, a globally empty plan, and locally empty ranks in a globally active plan. Include dense B>1, compact GVA, value-first state, a non-power-of-two group, and a subgroup before claiming general support.

The implementation order within this draft is:

1. Sparse exchange and optional summary primitives, preserving the existing AllGather path.
2. Common nonzero-state apply and state P2P, followed by independently validated ordered RD and reset plans.
3. Differentiable Ulysses composition and explicit head transport/computation controls.
4. Invocation-scoped checkpoint entry-state reuse and lifecycle validation.
5. Hierarchical groups and a bounded protocol selector driven by measured stage costs and memory limits.

The selector is not a promise that logarithmic dependency depth always wins. It must include preparation readiness, per-round launch and apply cost, topology contention, layout copies, long-lived caches, and the qualified backend/shape range. Keep experimental protocols opt-in until these costs and numerical contracts are established.
