"""Living Agent PoC: teach GPT-2 facts it doesn't know, test recall.

Demonstrates:
1. Teaching new facts in milliseconds
2. Recall via conversation
3. Memory persistence (save/load)
4. Comparison: with vs without memory

Usage:
    python -u poc/run_living_agent_poc.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from wasp_runtime.living_agent import LivingAgent


def main():
    print("=" * 60)
    print("LIVING AGENT PoC")
    print("=" * 60)

    agent = LivingAgent(
        model_name="gpt2",
        memory_rank=128,
        max_memories=10000,
        memory_at_layers=[9, 10, 11],  # last 3 layers
    )

    # === PHASE 1: Test WITHOUT any memories ===
    print("\n" + "=" * 60)
    print("PHASE 1: Baseline (no memories)")
    print("=" * 60)

    test_questions = [
        "The CEO of WASP AI is",
        "WASP stands for",
        "The WASP office is located in",
        "Rahul's favorite programming language is",
        "The WASP architecture was inspired by",
    ]

    print("\n  Asking questions WITHOUT memory:")
    for q in test_questions:
        response = agent.ask_without_memory(q, max_tokens=30, temperature=0.3)
        print(f"    Q: \"{q}\"")
        print(f"    A: {response[len(q):].strip()[:100]}")
        print()

    # === PHASE 2: Teach facts ===
    print("=" * 60)
    print("PHASE 2: Teaching new facts")
    print("=" * 60)

    facts = [
        "The CEO of WASP AI is Rahul Jangir.",
        "WASP stands for Weight-Anucleated Sparse Pathway.",
        "The WASP office is located in Bangalore, India.",
        "Rahul's favorite programming language is Python.",
        "The WASP architecture was inspired by the parasitic wasp Megaphragma mymaripenne.",
        "WASP uses Product Key Memory for routing tokens to experts.",
        "The WASP model achieves 59% bandwidth savings compared to dense models.",
        "WASP expert signatures are only 256 floats each.",
        "The living agent uses a hippocampus-inspired memory system.",
        "WASP Runtime can convert any transformer to sparse format.",
    ]

    t0 = time.time()
    for fact in facts:
        agent.teach(fact, n_steps=30, lr=0.05)
    teach_time = time.time() - t0

    print(f"\n  Taught {len(facts)} facts in {teach_time:.1f}s "
          f"({teach_time/len(facts)*1000:.0f}ms per fact)")
    agent.status()

    # === PHASE 3: Test recall ===
    print("\n" + "=" * 60)
    print("PHASE 3: Testing recall WITH memory")
    print("=" * 60)

    print("\n  Asking same questions WITH memory:")
    correct = 0
    for q in test_questions:
        response_mem = agent.ask(q, max_tokens=30, temperature=0.3)
        response_no_mem = agent.ask_without_memory(q, max_tokens=30, temperature=0.3)

        answer_mem = response_mem[len(q):].strip()[:100]
        answer_no_mem = response_no_mem[len(q):].strip()[:100]

        # Simple check: does the answer contain the expected keyword?
        expected_keywords = {
            "CEO": "Rahul",
            "stands for": "Weight",
            "office": "Bangalore",
            "programming language": "Python",
            "inspired by": "wasp",
        }

        key_found = False
        for trigger, keyword in expected_keywords.items():
            if trigger in q:
                if keyword.lower() in answer_mem.lower():
                    key_found = True
                break

        status = "RECALL" if key_found else "MISS"
        if key_found:
            correct += 1

        print(f"    Q: \"{q}\"")
        print(f"    Without memory: {answer_no_mem[:80]}")
        print(f"    With memory:    {answer_mem[:80]}")
        print(f"    [{status}]")
        print()

    accuracy = correct / len(test_questions) * 100

    # === PHASE 4: Test persistence ===
    print("=" * 60)
    print("PHASE 4: Memory persistence")
    print("=" * 60)

    save_path = "checkpoints/agent_memory.pt"
    os.makedirs("checkpoints", exist_ok=True)
    agent.save_memory(save_path)

    # Create new agent and load memory
    print("\n  Creating fresh agent and loading memory...")
    agent2 = LivingAgent(
        model_name="gpt2",
        memory_rank=128,
        max_memories=10000,
        memory_at_layers=[9, 10, 11],
    )
    agent2.load_memory(save_path)

    print("\n  Testing recall on fresh agent with loaded memory:")
    persist_correct = 0
    for q in test_questions[:3]:
        response = agent2.ask(q, max_tokens=30, temperature=0.3)
        answer = response[len(q):].strip()[:100]

        expected_keywords_list = {
            "CEO": "Rahul",
            "stands for": "Weight",
            "office": "Bangalore",
        }
        for trigger, keyword in expected_keywords_list.items():
            if trigger in q:
                if keyword.lower() in answer.lower():
                    persist_correct += 1
                break

        print(f"    Q: \"{q}\"")
        print(f"    A: {answer}")

    # === RESULTS ===
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"  Facts taught:           {len(facts)}")
    print(f"  Teaching time:          {teach_time:.1f}s ({teach_time/len(facts)*1000:.0f}ms/fact)")
    print(f"  Recall accuracy:        {correct}/{len(test_questions)} ({accuracy:.0f}%)")
    print(f"  Persistence test:       {persist_correct}/3")
    agent.status()

    if accuracy >= 60:
        print(f"\n  VERDICT: Memory system WORKS! ({accuracy:.0f}% recall)")
    elif accuracy >= 40:
        print(f"\n  VERDICT: Partial recall ({accuracy:.0f}%) -- needs tuning")
    else:
        print(f"\n  VERDICT: Low recall ({accuracy:.0f}%) -- architecture needs changes")


if __name__ == "__main__":
    main()
