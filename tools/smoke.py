#!/usr/bin/env python3
"""End-to-end smoke suite for Muse Glimmer 1.5 (arithmetic, 4.7K prefix reuse, tool call, video)."""
import argparse
import glob
import json
import urllib.error
import urllib.request
from pathlib import Path

RED_BLUE_GIF = (
    "R0lGODlhOAA4AIEAANweHgAAAAAAAAAAACH/C05FVFNDQVBFMi4wAwEAAAAh+QQAZAAAACwAAAAAOAA4AAAIXQADABhIsKDBgwgT"
    "KlzIsKHDhxAjSpxIsaLFixgzatzIsaPHjyBDihxJsqTJkyhTqlzJsqXLlzBjypxJs6bNmzhz6tzJs6fPn0CDCh1KtKjRo0iTKl3K"
    "tKnTpzcDAgAh+QQBZAACACwAAAAAAgABAIHcHh4AAAAAAAAAAAAIBQABBAgIACH5BAFkAAIALAAAAAA4ADgAgR483AAAAAAAAAAA"
    "AAhdAAMAGEiwoMGDCBMqXMiwocOHECNKnEixosWLGDNq3Mixo8ePIEOKHEmypMmTKFOqXMmypcuXMGPKnEmzps2bOHPq3Mmzp8+f"
    "QIMKHUq0qNGjSJMqXcq0qdOnNwMCACH5BAFkAAIALAAAAAACAAEAgR483AAAAAAAAAAAAAgFAAEECAgAOw=="
)


def read_vram_gib() -> float:
    peak = 0.0
    for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        try:
            tot = int(Path(p).with_name("mem_info_vram_total").read_text().strip())
            if tot > (1 << 30):
                used = int(Path(p).read_text().strip()) / (1024 ** 3)
                peak = max(peak, used)
        except OSError:
            pass
    return peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--expect-model", default="muse-glimmer-1.5")
    ap.add_argument(
        "--max-vram-gib",
        type=float,
        default=0.0,
        help="If > 0, assert sysfs VRAM usage (GiB) stays at or below this ceiling after every check",
    )
    args = ap.parse_args()

    def request(path, payload=None):
        url = f"http://127.0.0.1:{args.port}/v1/{path}"
        data = json.dumps(payload).encode() if payload else None
        req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            raise SystemExit(f"HTTP {err.code} {err.read().decode(errors='replace')}") from err

    def check_vram(stage: str) -> float:
        v = read_vram_gib()
        if args.max_vram_gib > 0 and v > args.max_vram_gib:
            raise SystemExit(f"VRAM exceeded ({stage}): {v:.3f} GiB > {args.max_vram_gib:.3f} GiB")
        return v

    def check_chat(model, prompt, expected, min_tokens=0):
        r = request("chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256,
            "reasoning_effort": "none",
            "temperature": 0,
            "seed": 1000,
        })
        choice = r["choices"][0]
        content = choice["message"].get("content") or ""
        usage = r["usage"]
        v = check_vram("chat")
        print(
            f"{model} p={usage['prompt_tokens']} c={usage['completion_tokens']} "
            f"{choice['finish_reason']} {content[:120]!r} vram={v:.3f}GiB",
            flush=True,
        )
        if usage["prompt_tokens"] <= min_tokens:
            raise SystemExit(f"Too few prompt tokens: {usage['prompt_tokens']} <= {min_tokens}")
        if expected not in content or choice["finish_reason"] != "stop":
            raise SystemExit(f"Expected {expected!r} in reply, got {content!r}")

    model_id = request("models")["data"][0]["id"]
    if args.expect_model and model_id != args.expect_model:
        raise SystemExit(f"Model ID mismatch: expected={args.expect_model}, got={model_id}")

    check_chat(model_id, "17 + 25 = ? Respond with only the answer.", "42")
    prefix = "Ignore the padding below.\n" + " apple" * 4608 + "\nEnd of padding.\n"
    for code in ("381596", "927314"):
        check_chat(model_id, prefix + f"Copy only this number exactly: {code}", code, 4096)

    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    r = request("chat/completions", {
        "model": model_id,
        "temperature": 0,
        "max_tokens": 1024,
        "reasoning_effort": "low",
        "messages": [{"role": "user", "content": "What's the weather in Osaka right now?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": schema,
            },
        }],
    })
    choice = r["choices"][0]
    message = choice["message"]
    calls = [c["function"] for c in message.get("tool_calls") or []]
    print(f"tool_call {message.get('content')!r} {calls} vram={check_vram('tool'):.3f}GiB", flush=True)
    if (
        choice["finish_reason"] != "tool_calls"
        or len(calls) != 1
        or calls[0]["name"] != "get_weather"
        or json.loads(calls[0]["arguments"]) != {"city": "Osaka"}
    ):
        raise SystemExit("Tool call did not match expected schema/arguments")
    if any("<|" in (message.get(k) or "") for k in ("content", "reasoning_content")):
        raise SystemExit("Raw special token leaked into response")

    r = request("chat/completions", {
        "model": model_id,
        "temperature": 0,
        "max_tokens": 1024,
        "reasoning_effort": "low",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": "data:image/gif;base64," + RED_BLUE_GIF}},
                {
                    "type": "text",
                    "text": "This clip shows two colours one after the other. Name them in order, "
                            "separated by a comma, and nothing else.",
                },
            ],
        }],
    })
    answer = (r["choices"][0]["message"].get("content") or "").lower()
    print(f"video {answer!r} vram={check_vram('video'):.3f}GiB", flush=True)
    if not 0 <= answer.find("red") < answer.find("blue"):
        raise SystemExit(f"Video colour order mismatch: {answer!r}")
    print("OK: 16GB Muse smoke passed", flush=True)


if __name__ == "__main__":
    main()
