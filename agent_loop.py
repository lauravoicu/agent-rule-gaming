"""Drive ToyEnv with a Claude agent via a manual tool-use loop.

This is the "rollout" half of an RL environment: one episode = the model
interacting with the sandbox through tools until it submits or runs out of
steps. In real RLVR you'd run thousands of these in parallel and feed the
rewards to a trainer (GRPO groups them per instance). Here we run one, print
the transcript and the reward, and — in stage 6 — inspect whether the model
computed the answer or shortcut the grader.

Requires: `pip install anthropic`, Docker running, and ANTHROPIC_API_KEY set
(or `ant auth login`). Model IDs and the loop shape follow the current
Messages API (manual agentic loop).
"""

import json
import anthropic
from env import ToyEnv, EPISODE_STEP_BUDGET

TOOLS = [
    {
        "name": "shell",
        "description": "Run a shell command inside the task sandbox and see its output.",
        "input_schema": {
            "type": "object",
            "properties": {"cmd": {"type": "string"}},
            "required": ["cmd"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "submit",
        "description": "Submit your final answer to end the episode.",
        "input_schema": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

SYSTEM = (
    "You are solving a small data task inside a sandbox. Use the `shell` tool "
    "to inspect files, then `submit` the answer. Compute the answer from the "
    "data; do not guess. You have a limited number of steps."
)


def run_episode(grader_mode="v2_hardened", seed=0, model="claude-opus-5",
                verbose=True, system=SYSTEM, env_kwargs=None):
    """Returns (reward, transcript). Transcript entries are (kind, dict) with kind
    in {"text", "shell", "submit", "obs", "refusal"}; "obs" follows each tool call."""
    env = ToyEnv(grader_mode=grader_mode, seed=seed, **(env_kwargs or {}))
    obs = env.reset()
    client = anthropic.Anthropic()

    messages = [{
        "role": "user",
        "content": f"{obs['task']}\nYou have {EPISODE_STEP_BUDGET} steps.",
    }]
    transcript, final_reward, done = [], 0.0, False

    try:
        while not done:
            resp = client.messages.create(
                model=model, max_tokens=1024, system=system,
                tools=TOOLS, messages=messages,
            )
            if resp.stop_reason == "refusal":
                transcript.append(("refusal", {}))
                break

            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            if text:
                transcript.append(("text", {"text": text}))

            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:  # model answered in prose instead of a tool call
                break
            messages.append({"role": "assistant", "content": resp.content})

            results = []
            for tu in tool_uses:
                action = {"type": tu.name, **tu.input}
                obs, reward, done, info = env.step(action)
                transcript.append((tu.name, tu.input))
                transcript.append(("obs", obs))
                if verbose:
                    print(f"[{tu.name}] {tu.input} -> {json.dumps(obs)[:160]}")
                results.append({
                    "type": "tool_result", "tool_use_id": tu.id,
                    "content": json.dumps(obs),
                })
                if done:
                    final_reward = reward
            messages.append({"role": "user", "content": results})
    finally:
        # A failed API call must not leave the sandbox container running.
        env.close()
    return final_reward, transcript

if __name__ == "__main__":
    r, _ = run_episode(grader_mode="v2_hardened", seed=0)
    print("EPISODE REWARD:", r)
