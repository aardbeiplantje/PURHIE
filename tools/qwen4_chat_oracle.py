#!/usr/bin/env python3
"""Expected chat renderings for the Qwen4 chat template, from the checkpoint's own encoder (encoding_qwen4.py).

  tools/qwen4_chat_oracle.py <checkpoint-dir> > perl/ROCm-Inference/t/resources/qwen4-chat.json

Each case has its inputs and the encoder's rendered string; t/15-qwen4-chat.t renders the same inputs with
lib/ROCm/Inference/Convert/templates/qwen4.jinja and compares. Re-run it when the encoder changes."""
import json
import sys

if len(sys.argv) != 2:
    sys.exit(__doc__)
sys.path.insert(0, sys.argv[1])
from encoding_qwen4 import Qwen4ChatEncoder  # noqa: E402

enc = Qwen4ChatEncoder(None)  # rendering needs no tokenizer

# keys in the order clients send them ("type" first); the function's own keys sorted, as the engine's tojson writes them
TOOL = {
    "type": "function",
    "function": {
        "description": "Get the weather",
        "name": "get_weather",
        "parameters": {
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
            "type": "object",
        },
    },
}

cases = []


def add(name, messages, tools=None, gen=True, enable_thinking=None, reasoning_effort=None):
    kw = {"add_generation_prompt": gen}
    if enable_thinking is not None:
        kw["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        kw["reasoning_effort"] = reasoning_effort
    expected = enc.render_string(messages, tools, **kw)
    cases.append({
        "name": name,
        "messages": messages,
        "tools": tools,
        "gen": gen,
        "enable_thinking": enable_thinking,
        "reasoning_effort": reasoning_effort,
        "expected": expected,
    })


plain = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
    {"role": "user", "content": "2+2?"},
]
add("plain", plain)
add("thinking_off", plain, enable_thinking=False)
add("thinking_on", plain, enable_thinking=True)
add("effort_low", plain, reasoning_effort="low")
add("no_generation_prompt", plain, gen=False)

history = [
    {"role": "user", "content": "Weather?"},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Need the tool.",
        "tool_calls": [{
            "id": "c1",
            "type": "function",
            "function": {
                "name": "get_weather",
                # sorted keys: the engine's Perl hashes are read in key order (PLAN: Qwen4 chat template)
                "arguments": {"city": "Paris", "days": 2, "extra": {"a": [1, 2]}, "metric": True},
            },
        }],
    },
    {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 21}'},
    {"role": "assistant", "content": "It's 21 C.", "reasoning_content": ""},
    {"role": "user", "content": "Thanks"},
]
add("history_tool_call", history)

add("tools_no_system", [{"role": "user", "content": "Weather in Paris?"}], tools=[TOOL])
add("tools_with_system", [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Weather in Paris?"},
], tools=[TOOL])
add("tools_bare_schema", [{"role": "user", "content": "Hi"}], tools=[TOOL["function"]])

parts = [
    {"role": "developer", "content": "Dev rules"},
    {"role": "user", "content": [
        {"type": "text", "text": "Look at this"},
        {"type": "image_url", "image_url": {"url": "x"}},
    ]},
    {"role": "assistant", "content": " spaced ", "reasoning": "  thought  "},
    {"role": "user", "content": "go on"},
]
add("developer_parts_reasoning_key", parts)

add("thinking_on_empty_history", [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": None},
    {"role": "user", "content": "again"},
], enable_thinking=True)

add("tool_call_no_args_or_empty", [
    {"role": "user", "content": "ping it"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "p1", "type": "function", "function": {"name": "ping"}},
        {"id": "p2", "type": "function", "function": {"name": "pong", "arguments": {}}},
    ]},
    {"role": "tool", "tool_call_id": "p1", "content": "ok"},
    {"role": "tool", "tool_call_id": "p2", "content": "ok"},
    {"role": "user", "content": "thanks"},
])

add("unicode_and_whitespace", [
    {"role": "user", "content": "Grüße 🌍"},
    {"role": "assistant", "content": "  Zürich\n\n", "reasoning_content": "\n  Stadt  \n", "tool_calls": [
        {"id": "z1", "type": "function", "function": {"name": "lookup", "arguments": {"city": "Zürich", "meta": {"name": "Zürich"}}}},
    ]},
    {"role": "tool", "tool_call_id": "z1", "content": "ok"},
    {"role": "user", "content": "ok?"},
])

add("effort_off_with_history", [
    {"role": "user", "content": "look"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "o1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}},
    ]},
    {"role": "tool", "tool_call_id": "o1", "content": "-3"},
    {"role": "user", "content": "and?"},
], enable_thinking=False)

add("system_image", [
    {"role": "system", "content": [
        {"type": "text", "text": "See the picture."},
        {"type": "image", "image": "p.png"},
    ]},
    {"role": "user", "content": "describe"},
])

add("empty_messages", [])

json.dump(cases, sys.stdout, ensure_ascii=False, indent=1)
sys.stdout.write("\n")
