# Living Agent: Persistent Dynamic Memory for LLMs

## The Vision

Transform any existing LLM (Mistral 7B, Llama, etc.) into a "living" agent that:
- **Remembers everything** you tell it, permanently
- **Grows** with each conversation, accumulating knowledge and personality
- **No retraining** -- memory writes happen in milliseconds, not hours
- **Low resource** -- millions of memories stored in megabytes
- **Instant recall** -- retrieves relevant memories in O(sqrt(N))

## The Core Idea

Every LLM has two problems:
1. **No persistent memory** -- it forgets everything after context window ends
2. **Can't learn new facts** -- updating requires expensive fine-tuning

We solve both by giving the LLM a **hippocampus** -- a fast-learning, persistent memory system layered on top of the frozen base model.

```
                     ┌──────────────────────┐
                     │   FROZEN BASE LLM    │ ← cortex (slow-learned, pre-trained)
                     │   (Mistral 7B etc)   │
                     └──────────┬───────────┘
                                │
                     ┌──────────▼───────────┐
                     │  WASP MEMORY LAYER   │ ← hippocampus (fast-learned, persistent)
                     │  (expert signatures) │
                     └──────────────────────┘
```

The base LLM stays frozen. ALL learning happens in the WASP memory layer.

## The Biological Parallel

This mirrors how the human brain actually works:

| Brain | LLM Equivalent | Learning Speed |
|-------|---------------|----------------|
| **Neocortex** | Base LLM weights (Mistral 7B) | Slow -- months/years of pre-training |
| **Hippocampus** | WASP memory expert signatures | Fast -- single exposure, instant write |
| **Associative recall** | Product Key Memory routing | Content-addressed -- similar inputs retrieve similar memories |
| **Memory consolidation** | Periodic expert signature refinement | Optional -- strengthen important memories over time |

## The Mathematical Framework

### Architecture

For each transformer layer i in the frozen LLM, add a parallel WASP memory branch:

```
Standard:    h_out = Attention(h) + FFN(h)

With Memory: h_out = Attention(h) + FFN(h) + α * MemoryRead(h)
```

Where α starts at 0 (no memory influence) and grows as memories are written.

### Memory Structure

The memory layer at each transformer layer consists of:

```
Shared projection:   W_down [d_model, rank]    -- projects to memory space
                     W_up   [rank, d_model]    -- projects back

Memory bank:         D [N_max, rank]           -- down-modulation signatures
                     U [N_max, rank]           -- up-modulation signatures

Router:              C_row [grid, d_key]       -- PKM row keys
                     C_col [grid, d_key]       -- PKM column keys

Write pointer:       next_free_slot            -- index of next unused expert
```

N_max = maximum number of memories (e.g., 1,000,000)
Each memory = 2 * rank floats = 256 floats = 1KB
1 million memories = 256MB per layer
12 layers = 3GB total for 1M memories

### Memory Write (Learning a New Fact)

When the user says "My name is Rahul" or "Remember that X = Y":

```python
def write_memory(model, memory_layer, text, target_response, n_steps=10):
    """Write a new memory in ~10 gradient steps (~50ms)."""
    
    # 1. Find a free expert slot
    slot = memory_layer.next_free_slot
    memory_layer.next_free_slot += 1
    
    # 2. Initialize this expert's signature
    memory_layer.D[slot] = torch.randn(rank) * 0.01
    memory_layer.U[slot] = torch.randn(rank) * 0.01
    
    # 3. Update PKM keys to make this slot findable
    #    Route key = projection of the input that triggered this memory
    h = model.encode(text)  # get hidden state
    memory_layer.update_routing_key(slot, h)
    
    # 4. Few-shot gradient descent on ONLY this expert's d and u
    d = memory_layer.D[slot].requires_grad_(True)
    u = memory_layer.U[slot].requires_grad_(True)
    optimizer = torch.optim.Adam([d, u], lr=0.01)
    
    for step in range(n_steps):
        # Forward pass through frozen LLM + this memory expert
        output = model_with_memory(text)
        loss = cross_entropy(output, target_response)
        
        optimizer.zero_grad()
        loss.backward()  # only d and u get gradients (everything else frozen)
        optimizer.step()
    
    # 5. Memory is now written -- this expert "knows" this fact
    memory_layer.D[slot] = d.detach()
    memory_layer.U[slot] = u.detach()
```

**Cost: ~10 gradient steps, ~50ms on GPU. Instant memory formation.**

### Memory Read (Retrieving During Conversation)

When the model processes any input, the memory layer automatically retrieves relevant memories:

```python
def memory_read(h, memory_layer):
    """Retrieve relevant memories for input h. O(sqrt(N)) routing."""
    
    # 1. Product Key Routing: find top-k most relevant memories
    q_row = h @ W_route_row                     # [d_key]
    q_col = h @ W_route_col                     # [d_key]
    scores_row = q_row @ C_row.T                # [grid]
    scores_col = q_col @ C_col.T                # [grid]
    top_row = topk(scores_row, k=8)             # 8 candidates
    top_col = topk(scores_col, k=8)             # 8 candidates
    candidates = cartesian(top_row, top_col)     # 64 candidates
    
    # 2. Epsilon%-max gating: activate only relevant memories
    gate = epsilon_max_gate(candidates.scores)   # variable number active
    
    # 3. Expert synthesis: combine active memory modulations
    h_down = h @ W_down                          # project to memory space
    memory_output = sum(
        gate[i] * gelu(h_down * D[candidates[i]]) * U[candidates[i]]
        for i in active_set
    )
    
    # 4. Project back and return as residual addition
    return memory_output @ W_up                  # [d_model]
```

**Cost: O(sqrt(N)) routing + k expert lookups. Same cost whether you have 1000 or 1,000,000 memories.**

### Memory Persistence

The memory bank (D, U, routing keys) is saved to disk as a simple file:

```python
# Save after each conversation
torch.save({
    "D": memory_layer.D,
    "U": memory_layer.U,
    "C_row": memory_layer.C_row,
    "C_col": memory_layer.C_col,
    "next_free_slot": memory_layer.next_free_slot,
    "metadata": memory_metadata,  # timestamps, sources, etc.
}, "agent_memory.pt")

# Load on startup
memory = torch.load("agent_memory.pt")
```

The base LLM is never modified. Only the memory file grows.

## What Makes This Different from RAG

| Feature | RAG | Living Agent Memory |
|---------|-----|-------------------|
| Storage | Text chunks in vector DB | Learned neural signatures |
| Retrieval | Embedding similarity search | Product Key routing (faster) |
| Integration | Paste text into context window | Modulate hidden states directly |
| Learning | None -- just stores text | Learns compressed representations |
| Context limit | Limited by window size | No limit -- memories are tiny |
| Inference cost | Longer context = slower | Fixed cost regardless of memory count |
| Quality | Depends on retrieval quality | Directly optimized for output quality |

## Why WASP Architecture Is Perfect for This

1. **Expert signatures are tiny** (256 floats = 1KB per memory) -- scale to millions
2. **PKM routing is O(sqrt(N))** -- 1M memories searched as fast as 1K
3. **Element-wise modulation is simple** -- learnable in 5-10 gradient steps
4. **Epsilon%-max gating adapts** -- simple queries retrieve 1-2 memories, complex queries retrieve 10+
5. **The shared projection (soma) is frozen** -- no catastrophic forgetting of base knowledge
6. **Memory can be organized hierarchically** -- recent memories, core memories, fading memories

## Use Cases

### Personal AI Assistant
```
Day 1: "My name is Rahul, I work on AI"
Day 2: "I'm building a sparse LLM called WASP"
Day 30: "What project am I working on?"
→ "You're building WASP, a sparse LLM architecture. You started about a month ago."
```

### Customer Support Agent
```
Each customer interaction writes memories about that customer.
Next time they call, the agent instantly recalls their history.
100K customers × 50 memories each = 5M memories = ~1.3GB
```

### Adaptive Tutor
```
Learns which topics the student struggles with.
Remembers their learning pace, preferred explanations.
Gets better at teaching THIS specific student over time.
```

### Game NPC
```
An NPC that remembers every interaction with the player.
Develops opinions, relationships, and personality over time.
Each NPC has its own memory bank (~10MB per NPC).
```

## Resource Requirements

| Memories | Storage | Retrieval Time | GPU RAM |
|----------|---------|---------------|---------|
| 1,000 | 256KB/layer | <1ms | Negligible |
| 10,000 | 2.5MB/layer | <1ms | ~30MB |
| 100,000 | 25MB/layer | <2ms | ~300MB |
| 1,000,000 | 250MB/layer | <5ms | ~3GB |

For Mistral 7B (32 layers) with 100K memories: ~800MB extra. Fits easily on any GPU.

## PoC Plan

### Minimum Viable PoC (30 minutes on M4 Pro)

1. Take GPT-2 Small (fits easily)
2. Add a WASP memory layer after the last transformer block
3. Write 10 facts the model doesn't know:
   - "The CEO of WASP AI is Rahul"
   - "WASP stands for Weight-Anucleated Sparse Pathway"
   - "The WASP office is in Bangalore"
   - etc.
4. Test recall: ask questions about these facts
5. Show the model answers correctly despite never being trained on this information

### What Success Looks Like

```
Before memory write:
  Q: "Who is the CEO of WASP AI?"
  A: "I don't have information about WASP AI..." (hallucination or refusal)

After memory write (50ms):
  Q: "Who is the CEO of WASP AI?"
  A: "The CEO of WASP AI is Rahul."
```

## Mathematical Proof of Feasibility

### Theorem: Memory Capacity

With N experts of rank r, the WASP memory layer can store at most N independent memories, each consisting of a function mapping from the r-dimensional soma space to itself.

For N = 1,000,000 and r = 128:
- Each memory captures a 128-dimensional modulation function
- Total capacity: 128M learnable parameters distributed across 1M memories
- Equivalent to a 128M parameter "memory network" on top of the base LLM
- But each memory is independently addressable and writable

### Theorem: Retrieval Complexity

PKM routing with grid size sqrt(N) requires:
- 2 * sqrt(N) dot products for scoring
- 2 * k top-k operations
- k^2 candidate evaluations

For N = 1M, k = 8: 2000 dot products + 64 evaluations = ~2064 operations
vs brute-force: 1,000,000 operations

**500x faster than linear scan.**

### Theorem: Write Speed

Writing one memory requires:
- 1 forward pass through the frozen LLM (fixed cost, same as inference)
- n_steps gradient updates on 2 * rank parameters only
- For rank=128, n_steps=10: 10 iterations on 256 parameters

Total: ~10 forward-backward passes on a tiny subset of parameters.
On GPU: ~50ms. On CPU: ~500ms.

**1000x faster than LoRA fine-tuning (which needs thousands of steps).**

## Open Questions

1. How many gradient steps are really needed to write a reliable memory?
2. Do memories interfere with each other (catastrophic forgetting within the memory bank)?
3. Can the epsilon%-max gating correctly select the right number of memories per query?
4. Does the memory modulation actually affect the output meaningfully, or does the frozen LLM dominate?
5. What's the optimal layer to attach the memory -- last layer? All layers? First + last?
