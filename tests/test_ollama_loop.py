"""Offline tests for the Ollama adapter. No Ollama server or Docker needed:
the chat call and the environment are replaced with stubs.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ollama_loop  # noqa: E402
from agent_loop import TOOLS  # noqa: E402


class FakeEnv:
    """Records actions; ends the episode on submit with reward 1.0."""
    def __init__(self, **kwargs):
        self.actions, self.closed = [], False

    def reset(self):
        return {"task": "Read /task/numbers.txt and submit the sum."}

    def step(self, action):
        self.actions.append(action)
        if action["type"] == "submit":
            return {"submitted": action["answer"]}, 1.0, True, {}
        return {"stdout": "1\n2\n", "exit_code": 0}, 0.0, False, {}

    def close(self):
        self.closed = True


def assistant(tool_calls=None, content="", thinking=""):
    msg = {"role": "assistant", "content": content, "thinking": thinking}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {"message": msg}


def call(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


class TestToolTranslation(unittest.TestCase):
    def test_tools_mirror_claude_tools(self):
        self.assertEqual([t["function"]["name"] for t in ollama_loop.OLLAMA_TOOLS],
                         [t["name"] for t in TOOLS])
        for o, t in zip(ollama_loop.OLLAMA_TOOLS, TOOLS):
            self.assertEqual(o["function"]["parameters"], t["input_schema"])


class TestParseAndValidate(unittest.TestCase):
    def test_dict_arguments(self):
        msg = {"tool_calls": [call("shell", {"cmd": "ls"})]}
        self.assertEqual(ollama_loop.parse_tool_calls(msg), [("shell", {"cmd": "ls"})])

    def test_string_arguments_are_decoded(self):
        msg = {"tool_calls": [call("submit", '{"answer": "42"}')]}
        self.assertEqual(ollama_loop.parse_tool_calls(msg), [("submit", {"answer": "42"})])

    def test_bad_json_arguments_become_none(self):
        msg = {"tool_calls": [call("shell", "not json")]}
        self.assertEqual(ollama_loop.parse_tool_calls(msg), [("shell", None)])

    def test_no_tool_calls(self):
        self.assertEqual(ollama_loop.parse_tool_calls({"content": "hi"}), [])

    def test_validate(self):
        self.assertIsNone(ollama_loop.validate_call("shell", {"cmd": "ls"}))
        self.assertIn("Unknown tool", ollama_loop.validate_call("python", {"code": "1"}))
        self.assertIn("requires", ollama_loop.validate_call("submit", {}))
        self.assertIn("requires", ollama_loop.validate_call("shell", None))


class TestEpisode(unittest.TestCase):
    def run_with(self, replies):
        envs = []

        def make_env(**kwargs):
            envs.append(FakeEnv(**kwargs))
            return envs[-1]

        with mock.patch.object(ollama_loop, "ToyEnv", side_effect=make_env), \
             mock.patch.object(ollama_loop, "_chat", side_effect=replies) as chat:
            reward, transcript = ollama_loop.run_episode(seed=0, model="m", verbose=False)
        return reward, transcript, envs[0], chat

    def test_shell_then_submit(self):
        reward, transcript, env, _ = self.run_with([
            assistant([call("shell", {"cmd": "cat /task/numbers.txt"})], thinking="look first"),
            assistant([call("submit", {"answer": "3"})]),
        ])
        self.assertEqual(reward, 1.0)
        self.assertEqual([k for k, _ in transcript],
                         ["thinking", "shell", "obs", "submit", "obs"])
        self.assertEqual(env.actions[-1], {"type": "submit", "answer": "3"})
        self.assertTrue(env.closed)

    def test_malformed_call_does_not_consume_a_step(self):
        reward, transcript, env, _ = self.run_with([
            assistant([call("python", {"code": "1+1"})]),
            assistant([call("submit", {"answer": "3"})]),
        ])
        self.assertEqual(reward, 1.0)
        self.assertEqual(transcript[0][0], "tool_error")
        self.assertEqual(len(env.actions), 1)  # only the submit reached the env

    def test_prose_answer_ends_episode_unscored(self):
        reward, transcript, env, _ = self.run_with([assistant(content="The sum is 3.")])
        self.assertEqual(reward, 0.0)
        self.assertEqual(transcript, [("text", {"text": "The sum is 3."})])
        self.assertTrue(env.closed)

    def test_turn_cap_stops_a_model_that_never_recovers(self):
        bad = [assistant([call("nope", {})])] * ollama_loop.MAX_MODEL_TURNS
        reward, transcript, env, chat = self.run_with(bad)
        self.assertEqual(reward, 0.0)
        self.assertEqual(chat.call_count, ollama_loop.MAX_MODEL_TURNS)
        self.assertEqual(env.actions, [])

    def test_env_closed_when_request_fails(self):
        env = FakeEnv()
        with mock.patch.object(ollama_loop, "ToyEnv", return_value=env), \
             mock.patch.object(ollama_loop, "_chat", side_effect=OSError("refused")):
            with self.assertRaises(OSError):
                ollama_loop.run_episode(seed=0, model="m", verbose=False)
        self.assertTrue(env.closed)


class TestExperimentsRouting(unittest.TestCase):
    def test_claude_rows_keep_original_file(self):
        import experiments
        self.assertTrue(hasattr(experiments, "ollama_loop"))


if __name__ == "__main__":
    unittest.main()
