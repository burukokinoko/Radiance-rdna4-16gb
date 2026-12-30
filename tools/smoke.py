#!/usr/bin/env python3
"""End-to-end smoke suite for Muse Glimmer 1.5 (arithmetic, 4.7K prefix reuse, tool call, video)."""
import argparse
import json
import urllib.error
import urllib.request

from vram_monitor import VramSampler, bytes_to_gib, exceeds_vram_limit, gib_to_bytes

RED_BLUE_GIF = (
    "R0lGODlhOAA4AIEAANweHgAAAAAAAAAAACH/C05FVFNDQVBFMi4wAwEAAAAh+QQAZAAAACwAAAAAOAA4AAAIXQADABhIsKDBgwgT"
    "KlzIsKHDhxAjSpxIsaLFixgzatzIsaPHjyBDihxJsqTJkyhTqlzJsqXLlzBjypxJs6bNmzhz6tzJs6fPn0CDCh1KtKjRo0iTKl3K"
    "tKnTpzcDAgAh+QQBZAACACwAAAAAAgABAIHcHh4AAAAAAAAAAAAIBQABBAgIACH5BAFkAAIALAAAAAA4ADgAgR483AAAAAAAAAAA"
    "AAhdAAMAGEiwoMGDCBMqXMiwocOHECNKnEixosWLGDNq3Mixo8ePIEOKHEmypMmTKFOqXMmypcuXMGPKnEmzps2bOHPq3Mmzp8+f"
    "QIMKHUq0qNGjSJMqXcq0qdOnNwMCACH5BAFkAAIALAAAAAACAAEAgR483AAAAAAAAAAAAAgFAAEECAgAOw=="
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--expect-model", default="muse-glimmer-1.5")
    ap.add_argument(
        "--max-vram-gib",
        type=float,
        default=0.0,
        help="If > 0, fail if target GPU sysfs VRAM is unreadable or its continuous byte-exact peak exceeds this ceiling",
    )
    ap.add_argument(
        "--gpu-card",
        default=None,
        help="Target DRM card (e.g. card1 or 1; required on multi-GPU hosts when --max-vram-gib > 0)",
    )
    args = ap.parse_args()
    require_vram = args.max_vram_gib > 0

    def request(path, payload=None):
        url = f"http://127.0.0.1:{args.port}/v1/{path}"
        data = json.dumps(payload).encode() if payload else None
        req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            raise SystemExit(f"HTTP {err.code} {err.read().decode(errors='replace')}") from err

    try:
        sampler = VramSampler(args.gpu_card, interval_s=0.1, require=require_vram)
        sampler.start()
    except RuntimeError as e:
        raise SystemExit(f"VRAM monitoring failed: {e}") from e

    def check_vram(stage: str) -> str:
        try:
            cur_b = sampler.sample_now_bytes()
        except RuntimeError as e:
            raise SystemExit(f"VRAM read failed ({stage}): {e}") from e
        peak_b = sampler.peak_bytes
        if require_vram:
            if cur_b is None or peak_b is None:
                raise SystemExit(f"VRAM unreadable ({stage}); cannot verify ceiling {args.max_vram_gib:.3f} GiB")
            if exceeds_vram_limit(peak_b, args.max_vram_gib):
                raise SystemExit(
                    f"VRAM peak exceeded ({stage}, {sampler.card_name}): "
                    f"peak={peak_b} B ({bytes_to_gib(peak_b):.3f} GiB) > "
                    f"{gib_to_bytes(args.max_vram_gib)} B ({args.max_vram_gib:.3f} GiB)"
                )
        if cur_b is None or peak_b is None:
            return "vram=n/a"
        return f"vram={bytes_to_gib(cur_b):.3f}GiB(peak={bytes_to_gib(peak_b):.3f}GiB,{sampler.card_name})"

    try:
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
            vstr = check_vram("chat")
            print(
                f"{model} p={usage['prompt_tokens']} c={usage['completion_tokens']} "
                f"{choice['finish_reason']} {content[:120]!r} {vstr}",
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
        print(f"tool_call {message.get('content')!r} {calls} {check_vram('tool')}", flush=True)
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
        print(f"video {answer!r} {check_vram('video')}", flush=True)
        if not 0 <= answer.find("red") < answer.find("blue"):
            raise SystemExit(f"Video colour order mismatch: {answer!r}")
    finally:
        try:
            sampler.stop()
        except RuntimeError as e:
            raise SystemExit(f"VRAM monitoring failed: {e}") from e

    if require_vram and (sampler.peak_bytes is None or exceeds_vram_limit(sampler.peak_bytes, args.max_vram_gib)):
        raise SystemExit(
            f"VRAM peak exceeded (final, {sampler.card_name}): "
            f"peak={sampler.peak_bytes} B ({sampler.peak_gib} GiB) > "
            f"{gib_to_bytes(args.max_vram_gib)} B ({args.max_vram_gib:.3f} GiB)"
        )
    print(
        f"OK: 16GB Muse smoke passed (card={sampler.card_name}, peak={sampler.peak_gib} GiB "
        f"[{sampler.peak_bytes} B], after={sampler.after_gib} GiB, samples={sampler.samples})",
        flush=True,
    )


if __name__ == "__main__":
    main()
