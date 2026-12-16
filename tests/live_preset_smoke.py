"""API smoke test using an existing role preset. It does not rewrite the preset."""

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request


def fetch(base, path, body=None):
    url = base + path
    request = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        message = error.read().decode(errors="replace")
        raise RuntimeError(f"{path}: HTTP {error.code}: {message[:1400]}") from error


def workflow(args, feature):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": args.model, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": args.clip, "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": args.vae}},
        "4": {"class_type": "MossCharacterPresetImage", "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "vae": ["3", 0],
            "preset": args.preset, "new_name": "", "adapter": args.adapter,
            "prompt": "Illustration of a person at a rainy train platform, medium shot, cream jacket",
            "negative_prompt": "",
            "width": 384, "height": 512, "seed": 42, "steps": args.steps, "cfg": 4.0,
            "sampler": "euler", "scheduler": "simple", "skip_layer": True,
            "strength": 1.0, "fidelity": 0.75, "token_budget": 4096,
            "preset_strengths": json.dumps({args.preset: {feature: 0.0}}, ensure_ascii=False),
        }},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:9902")
    parser.add_argument("--preset", default="MOSS-sft-smoke-20261212.safetensors")
    parser.add_argument("--model", default="moss_image_sft_int8_convrot.safetensors")
    parser.add_argument("--clip", default="qwen3.5_9b_w4a8_gptq.safetensors")
    parser.add_argument("--vae", default="flux2-vae_small.safetensors")
    parser.add_argument("--adapter", default="snapref_moss_v1_pre1.safetensors")
    parser.add_argument("--feature", default="制服")
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()

    base = args.url.rstrip("/")
    query = urllib.parse.urlencode({"preset": args.preset})
    info = fetch(base, "/moss_character/preset_details?" + query)["preset"]
    names = [item["name"] for item in info["features"]]
    if args.feature not in names:
        raise ValueError(f"Unknown feature {args.feature!r}. Preset groups: {names}")
    print(f'{info["name"]}: {info["tokens"]} tokens, {info["sources"]} sources; disabling {args.feature!r}', flush=True)

    job = fetch(base, "/prompt", {"prompt": workflow(args, args.feature)})["prompt_id"]
    print("Queued", job, flush=True)
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        record = fetch(base, "/history/" + job).get(job)
        if record is not None:
            if record["status"]["status_str"] != "success":
                errors = [message.get("exception_message", "") for kind, message in record["status"].get("messages", [])
                          if kind == "execution_error"]
                raise RuntimeError("; ".join(errors) or record["status"]["status_str"])
            images = record["outputs"]["4"]["images"]
            assert images, "No preview image returned"
            assert fetch(base, "/moss_character/preset_details?" + query)["preset"] == info, "Preset metadata changed"
            print("Completed", images, flush=True)
            return
        time.sleep(2)
    raise TimeoutError(f"ComfyUI job is still pending or running: {job}")


if __name__ == "__main__":
    main()
