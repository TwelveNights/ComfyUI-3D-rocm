"""Validate and run a shipped example on a dedicated local ComfyUI server."""

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def to_prompt(graph, schema):
    """Expand the shipped Hunyuan 2.1 subgraph, using the saved inner widget defaults."""
    from copy import deepcopy

    graph = deepcopy(graph)
    groups = {g["id"]: g for g in graph.get("definitions", {}).get("subgraphs", [])}
    for instance in list(graph["nodes"]):
        if instance["type"] not in groups:
            continue
        sub = groups[instance["type"]]
        graph["nodes"].remove(instance)
        prefix = str(instance["id"]) + ":"
        upstream = {link[4]: link[1:3] for link in graph["links"] if link[3] == instance["id"]}
        for child in sub["nodes"]:
            child["id"] = prefix + str(child["id"])
            for port in child["inputs"]:
                if port.get("link") is not None:
                    port["link"] = prefix + str(port["link"])
            graph["nodes"].append(child)
        for edge in sub["links"]:
            src, slot = edge["origin_id"], edge["origin_slot"]
            dst = edge["target_id"]
            if dst < 0:
                for link in graph["links"]:
                    if link[1] == instance["id"] and link[2] == edge["target_slot"]:
                        link[1:3] = [prefix + str(src), slot]
                continue
            if src < 0 and slot not in upstream:
                # Exposed widgets have identical saved values on the inner nodes.
                port = next(n for n in sub["nodes"] if n["id"] == prefix + str(dst))["inputs"][edge["target_slot"]]
                port["link"] = None
                continue
            origin = upstream[slot] if src < 0 else [prefix + str(src), slot]
            graph["links"].append(
                [prefix + str(edge["id"]), *origin, prefix + str(dst), edge["target_slot"], edge["type"]]
            )

    links = {i: (a, sa, b, sb, t) for i, a, sa, b, sb, t in graph["links"]}
    prompt = {}
    for node in graph["nodes"]:
        kind = node["type"]
        if kind in ("MarkdownNote", "Note"):
            continue
        definition = schema[kind]["input"]
        args = {}
        values = iter(node.get("widgets_values", []))
        ports = {p["name"]: p.get("link") for p in node["inputs"]}
        for section in ("required", "optional"):
            for name, spec in definition.get(section, {}).items():
                typ = spec[0]
                props = spec[1] if len(spec) > 1 else {}
                if ports.get(name) is not None:
                    src, slot, _, _, _ = links[ports[name]]
                    args[name] = [str(src), slot]
                elif isinstance(typ, list) or typ in (
                    "COMBO",
                    "COMFY_DYNAMICCOMBO_V3",
                    "BOOLEAN",
                    "FLOAT",
                    "STRING",
                    "INT",
                    "COLOR",
                ):
                    value = next(values, None)
                    if value is not None:
                        args[name] = value
                        if typ == "COMFY_DYNAMICCOMBO_V3":
                            option = next(o for o in props["options"] if o["key"] == value)
                            for subname in option["inputs"].get("required", {}):
                                args[f"{name}.{subname}"] = next(values)
                        if props.get("control_after_generate"):
                            next(values)
                if section == "required" and name not in args:
                    raise ValueError(f"{kind} missing {name}")
        prompt[str(node["id"])] = {"class_type": kind, "inputs": args}
    return prompt


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--image", help="Override the file name for single-image workflows")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()

    def request(path, data=None):
        payload = json.dumps(data).encode() if data else None
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/{path}", payload, timeout=120) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read().decode()[:2000]) from exc

    schema = request("object_info")
    failed = []
    for file in args.files:
        print(file, flush=True)
        try:
            graph = json.loads(file.read_text(encoding="utf8"))
            if args.image:
                images = [n for n in graph["nodes"] if n["type"] == "LoadImage"]
                if len(images) != 1:
                    raise ValueError("--image requires a single input workflow")
                images[0]["widgets_values"][0] = args.image
            start = time.perf_counter()
            submission = request("prompt", {"prompt": to_prompt(graph, schema)})
            uid = submission["prompt_id"]
            while True:
                item = request("history/" + uid).get(uid)
                if item:
                    break
                time.sleep(1)
            if item["status"]["status_str"] != "success":
                raise RuntimeError(str(item["status"]["messages"][-1])[:2000])
            print(round(time.perf_counter() - start, 2), "s", str(item["outputs"])[:450], flush=True)
        except Exception as exc:
            print(exc, flush=True)
            failed.append(str(file))
    if failed:
        raise SystemExit(f"Failed: {failed}")


if __name__ == "__main__":
    run()
