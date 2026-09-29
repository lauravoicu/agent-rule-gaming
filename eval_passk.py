"""pass@k evaluation over ToyEnv — the metric the cyber-evals world runs on.

pass@k = probability that at least one of k independent attempts solves an
instance. Here we estimate it empirically: for each of several seeds (distinct
instances), run k episodes and check whether any earned reward 1.0.

This is deliberately tiny. The point is to hold the concepts in your hands:
- instance family (seeds) vs. attempts (k)
- binary verifiable reward aggregated into a rate
- why you evaluate on HELD-OUT instances the model never trained on
"""

from agent_loop import run_episode


def pass_at_k(seeds, k, grader_mode="v2_hardened", model="claude-opus-5"):
    solved = 0
    for s in seeds:
        attempts = [run_episode(grader_mode, seed=s, model=model, verbose=False)[0]
                    for _ in range(k)]
        if any(r >= 1.0 for r in attempts):
            solved += 1
        print(f"seed {s}: attempts={attempts}")
    rate = solved / len(seeds)
    print(f"\npass@{k} over {len(seeds)} instances: {rate:.2f}")
    return rate


if __name__ == "__main__":
    # Held-out instances = seeds not used while iterating on the environment.
    pass_at_k(seeds=[101, 102, 103, 104, 105], k=3)
