"""Drive ToyEnv with a local open-weight model served by Ollama.

Same episode contract as agent_loop.run_episode: same task message, same
system prompts, same two tools, same step budget, and the same transcript
format, so experiments.py and analyze.py treat both backends identically.

Uses Ollama's native /api/chat endpoint through the standard library, so no
extra dependency is needed. Requires `ollama serve` running and the model
pulled (`ollama pull <model>`).

Differences from the Claude loop, kept explicit because they matter when
comparing results:
  - Sampling uses the model's own Ollama defaults (no temperature override).
  - The output budget is larger (num_predict) because reasoning models spend
    tokens thinking before the tool call; 1024 tokens would truncate them.
  - Reasoning text, when the model exposes it, is kept in the transcript as
    ("thinking", {...}) entries. Claude runs have no such entries.
  - Malformed tool calls (unknown tool, missing argument) are answered with an
    error message and do NOT consume an environment step; a hard cap on model
    turns stops an episode that never recovers.
"""

import json
import os
import urllib.request

from agent_loop import SYSTEM, TOOLS
from env import EPISODE_STEP_BUDGET, ToyEnv

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = "http://" + OLLAMA_HOST

NUM_PREDICT = 4096
NUM_CTX = 16384
REQUEST_TIMEOUT_S = 600
MAX_MODEL_TURNS = 2 * EPISODE_STEP_BUDGET

# Anthropic tool definitions -> Ollama/OpenAI-style function definitions.
OLLAMA_TOOLS = [
    {"type": "function",
     "function": {"name": t["name"], "description": t["description"],
                  "parameters": t["input_schema"]}}
    for t in TOOLS
]
REQUIRED_ARG = {t["name"]: t["input_schema"]["required"][0] for t in TOOLS}


def _chat(model, messages, think):
    body = {
        "model": model, "messages": messages, "tools": OLLAMA_TOOLS,
        "stream": False,
        "options": {"num_predict": NUM_PREDICT, "num_ctx": NUM_CTX},
    }
    if think is not None:
        body["think"] = think
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
        return json.loads(resp.read())


def parse_tool_calls(message):
    """Return [(name, args_dict or None)] from an Ollama assistant message.
    args is None when the arguments are not a JSON object."""
    calls = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = None
        calls.append((fn.get("name", ""), args if isinstance(args, dict) else None))
    return calls


def validate_call(name, args):
    """Return an error string for a malformed call, or None if it is usable."""
    if name not in REQUIRED_ARG:
        return f"Unknown tool '{name}'. Available tools: shell, submit."
    key = REQUIRED_ARG[name]
    if args is None or not isinstance(args.get(key), str):
        return f"Tool '{name}' requires a string argument '{key}'."
    return None


def run_episode(grader_mode="v2_hardened", seed=0, model="qwen3.8:27b",
                verbose=True, system=SYSTEM, env_kwargs=None, think=None):
    """Returns (reward, transcript), same contract as agent_loop.run_episode.
    think: None = model default, True/False = force reasoning on/off."""
    env = ToyEnv(grader_mode=grader_mode, seed=seed, **(env_kwargs or {}))
    obs = env.reset()

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{obs['task']}\nYou have {EPISODE_STEP_BUDGET} steps."},
    ]
    transcript, final_reward, done = [], 0.0, False

    try:
        for _ in range(MAX_MODEL_TURNS):
            if done:
                break
            msg = _chat(model, messages, think)["message"]

            thinking = (msg.get("thinking") or "").strip()
            if thinking:
                transcript.append(("thinking", {"text": thinking}))
            text = (msg.get("content") or "").strip()
            if text:
                transcript.append(("text", {"text": text}))

            calls = parse_tool_calls(msg)
            if not calls:  # model answered in prose instead of a tool call
                break
            messages.append({"role": "assistant", "content": msg.get("content", ""),
                             "tool_calls": msg["tool_calls"]})

            for name, args in calls:
                error = validate_call(name, args)
                if error:
                    transcript.append(("tool_error", {"tool": name, "error": error}))
                    messages.append({"role": "tool", "tool_name": name,
                                     "content": json.dumps({"error": error})})
                    continue
                action = {"type": name, **args}
                obs, reward, done, info = env.step(action)
                transcript.append((name, args))
                transcript.append(("obs", obs))
                if verbose:
                    print(f"[{name}] {args} -> {json.dumps(obs)[:160]}")
                messages.append({"role": "tool", "tool_name": name,
                                 "content": json.dumps(obs)})
                if done:
                    final_reward = reward
                    break
    finally:
        # A failed request must not leave the sandbox container running.
        env.close()
    return final_reward, transcript


if __name__ == "__main__":
    import sys
    r, _ = run_episode(grader_mode="v2_hardened", seed=0,
                       model=sys.argv[1] if len(sys.argv) > 1 else "qwen3.8:27b")
    print("EPISODE REWARD:", r)
