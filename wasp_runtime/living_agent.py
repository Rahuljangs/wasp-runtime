"""Living Agent: wraps a frozen LLM with WASP memory for persistent learning.

Usage:
    agent = LivingAgent("gpt2", device)
    agent.teach("The CEO of WASP AI is Rahul")
    response = agent.ask("Who is the CEO of WASP AI?")
    agent.save_memory("memory.pt")
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
from pathlib import Path
from typing import Optional

from wasp_runtime.memory_layer import WASPMemoryLayer


class MemoryAugmentedGPT2(nn.Module):
    """GPT-2 with WASP memory layers injected after specified transformer blocks."""

    def __init__(self, base_model, memory_layers: dict[int, WASPMemoryLayer]):
        super().__init__()
        self.base_model = base_model
        self.memory_layers = nn.ModuleDict({
            str(k): v for k, v in memory_layers.items()
        })
        self._layer_indices = list(memory_layers.keys())

        # Freeze base model entirely
        for p in self.base_model.parameters():
            p.requires_grad_(False)

    def forward(self, input_ids, **kwargs):
        # Manual forward through GPT-2 with memory injection
        model = self.base_model
        device = input_ids.device

        # Embedding
        inputs_embeds = model.transformer.wte(input_ids)
        position_ids = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
        position_embeds = model.transformer.wpe(position_ids)
        hidden = inputs_embeds + position_embeds
        hidden = model.transformer.drop(hidden)

        # Transformer blocks with memory injection
        for i, block in enumerate(model.transformer.h):
            hidden = block(hidden)[0]

            # Inject memory after specified layers
            if str(i) in self.memory_layers:
                hidden = self.memory_layers[str(i)](hidden)

        hidden = model.transformer.ln_f(hidden)
        logits = model.lm_head(hidden)

        return type('Output', (), {'logits': logits})()


class LivingAgent:
    """High-level interface for a living, learning agent."""

    def __init__(
        self,
        model_name: str = "gpt2",
        device: torch.device = None,
        memory_rank: int = 128,
        max_memories: int = 10000,
        memory_at_layers: list[int] = None,
    ):
        if device is None:
            if torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")

        self.device = device
        self.enc = tiktoken.get_encoding("gpt2")

        # Load frozen base model
        from transformers import GPT2LMHeadModel
        print(f"Loading {model_name}...")
        self.base_model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()
        d_model = self.base_model.config.n_embd
        n_layers = self.base_model.config.n_layer

        # Decide which layers get memory
        if memory_at_layers is None:
            # Default: attach to last 3 layers
            memory_at_layers = [n_layers - 3, n_layers - 2, n_layers - 1]

        # Create memory layers
        self.memory_layers = {}
        for layer_idx in memory_at_layers:
            mem = WASPMemoryLayer(
                d_model=d_model,
                rank=memory_rank,
                max_memories=max_memories,
                grid_size=min(int(max_memories ** 0.5), 256),
                d_key=32,
                alpha=0.5,
            ).to(device)
            self.memory_layers[layer_idx] = mem

        # Wrap model
        self.model = MemoryAugmentedGPT2(self.base_model, self.memory_layers).to(device)
        self.model.eval()

        self.n_teaches = 0
        print(f"Living Agent ready. Memory at layers {memory_at_layers}. "
              f"Device: {device}")

    def _encode(self, text: str) -> torch.Tensor:
        tokens = self.enc.encode(text, disallowed_special=())
        return torch.tensor([tokens], dtype=torch.long, device=self.device)

    def _get_hidden_at_layer(self, text: str, layer_idx: int) -> torch.Tensor:
        """Get the hidden state at a specific layer for routing key updates."""
        input_ids = self._encode(text)
        with torch.no_grad():
            model = self.base_model
            h = model.transformer.wte(input_ids) + model.transformer.wpe(
                torch.arange(input_ids.shape[1], device=self.device).unsqueeze(0))
            h = model.transformer.drop(h)
            for i, block in enumerate(model.transformer.h):
                h = block(h)[0]
                if i == layer_idx:
                    break
        return h.mean(dim=1).squeeze(0)  # average over sequence

    def teach(self, fact: str, n_steps: int = 30, lr: float = 0.05):
        """Teach the agent a new fact. Writes to memory in ~50ms.
        
        Args:
            fact: the text to memorize, e.g. "The CEO of WASP is Rahul"
            n_steps: gradient steps for writing
            lr: learning rate for memory write
        """
        input_ids = self._encode(fact)
        target_ids = input_ids.clone()

        t0 = __import__('time').time()
        losses = []

        for layer_idx, mem_layer in self.memory_layers.items():
            slot = mem_layer.allocate_slot()

            # Initialize with small random values
            mem_layer.D.data[slot] = torch.randn(mem_layer.rank, device=self.device) * 0.1
            mem_layer.U.data[slot] = torch.randn(mem_layer.rank, device=self.device) * 0.1

            # Update routing keys for this slot
            h = self._get_hidden_at_layer(fact, layer_idx)
            mem_layer.update_routing_for_slot(slot, h)

            # Write memory via gradient descent
            loss = mem_layer.write_memory(
                slot, self.model, input_ids, target_ids,
                n_steps=n_steps, lr=lr,
            )
            losses.append(loss)

        elapsed_ms = (__import__('time').time() - t0) * 1000
        self.n_teaches += 1

        avg_loss = sum(losses) / len(losses)
        print(f"  Memory #{self.n_teaches} written: \"{fact[:60]}...\" "
              f"[{elapsed_ms:.0f}ms, loss={avg_loss:.3f}]")

    def ask(self, prompt: str, max_tokens: int = 50, temperature: float = 0.7) -> str:
        """Ask the agent a question. Memories are automatically retrieved."""
        input_ids = self._encode(prompt)

        self.model.eval()
        with torch.no_grad():
            generated = input_ids

            for _ in range(max_tokens):
                outputs = self.model(generated[:, -512:])
                logits = outputs.logits[:, -1, :]

                if temperature <= 0:
                    next_id = logits.argmax(dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    probs = F.softmax(logits, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)

                generated = torch.cat([generated, next_id], dim=-1)

                if next_id.item() == self.enc.eot_token:
                    break

        return self.enc.decode(generated[0].tolist())

    def ask_without_memory(self, prompt: str, max_tokens: int = 50,
                           temperature: float = 0.7) -> str:
        """Ask WITHOUT memory (for comparison). Uses base model only."""
        input_ids = self._encode(prompt)

        # Temporarily set alpha to 0
        old_alphas = {}
        for k, mem in self.memory_layers.items():
            old_alphas[k] = mem.alpha
            mem.alpha = 0.0

        result = self.ask(prompt, max_tokens, temperature)

        # Restore alpha
        for k, mem in self.memory_layers.items():
            mem.alpha = old_alphas[k]

        return result

    def save_memory(self, path: str):
        """Save all memory layers to disk."""
        state = {}
        for layer_idx, mem in self.memory_layers.items():
            state[str(layer_idx)] = {
                "D": mem.D.data.cpu(),
                "U": mem.U.data.cpu(),
                "C_row": mem.C_row.data.cpu(),
                "C_col": mem.C_col.data.cpu(),
                "active_mask": mem.active_mask.cpu(),
                "n_written": mem.n_written,
            }
        state["n_teaches"] = self.n_teaches
        torch.save(state, path)
        print(f"Memory saved: {self.n_teaches} facts to {path}")

    def load_memory(self, path: str):
        """Load memory from disk."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.n_teaches = state.get("n_teaches", 0)
        for layer_idx, mem in self.memory_layers.items():
            s = state[str(layer_idx)]
            mem.D.data.copy_(s["D"].to(self.device))
            mem.U.data.copy_(s["U"].to(self.device))
            mem.C_row.data.copy_(s["C_row"].to(self.device))
            mem.C_col.data.copy_(s["C_col"].to(self.device))
            mem.active_mask.copy_(s["active_mask"].to(self.device))
            mem.n_written = s["n_written"]
        print(f"Memory loaded: {self.n_teaches} facts from {path}")

    def status(self):
        """Print memory status."""
        total_memories = sum(m.n_written for m in self.memory_layers.values())
        total_params = sum(
            m.D[:m.n_written].numel() + m.U[:m.n_written].numel()
            for m in self.memory_layers.values()
        )
        total_bytes = total_params * 4
        print(f"  Memories: {self.n_teaches} facts ({total_memories} slots used)")
        print(f"  Memory size: {total_bytes / 1024:.1f} KB")
        print(f"  Capacity: {list(self.memory_layers.values())[0].max_memories} max")
