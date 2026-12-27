# Sutra WSP-004 v1. Paste into ONE NEW cell after a successful standalone 004.
# Use the existing free, private Colab GPU only. Never rerun the loading cell.
def repeated_tokens(ids):
    """Longest exact consecutive repetition. A flag requires human review."""
    best = dict(period=0, copies=0, span=0, start=None)
    for width in range(1, min(64, len(ids) // 3) + 1):
        streak = 0
        for i in range(width, len(ids)):
            streak = streak + 1 if ids[i] == ids[i-width] else 0
            copies = 1 + streak // width
            span = width * copies
            if copies >= 3 and span >= 24 and span > best["span"]:
                best = dict(period=width, copies=copies, span=span, start=i+1-span)
    return best


def summarize(ids, eos, close, thinking):
    stop = bool(ids and ids[-1] in eos)
    body = ids[:-1] if stop else ids
    final = body[body.index(close)+1:] if close in body else ([] if thinking else body)
    return dict(tokens=len(ids), finish="eos" if stop else "length" if len(ids)==256 else "other",
                think_closed=close in body, repeat=repeated_tokens(body)), final


def extract_integer(answer, finish):
    import re
    if not answer.strip() or finish != "eos":
        return None
    text = answer.strip()
    return text if re.fullmatch(r"-?[0-9]{1,12}", text) else None


def order_cases():
    """Keep each answer invariant while reversing the two clauses or addends."""
    pairs = [
        ("R1", 2, 5, 1, 4),
        ("R2", 3, 7, 4, 5),
        ("R3", 1, 6, 3, 5),
    ]
    cases = []
    for case, a, b, c, d in pairs:
        for order, (x, y, z, w) in enumerate(((a, b, c, d), (c, d, a, b))):
            text = (f"Find the smallest positive integer leaving remainder {x} when divided by {y}"
                    f" and remainder {z} when divided by {w}.")
            cases.append((case, order, x, text))
    for case, a, b in (("S1", 18, 27), ("S2", 46, 13)):
        for order, (x, y) in enumerate(((a, b), (b, a))):
            cases.append((case, order, x, f"What is {x} plus {y}?"))
    # Separate pair members and alternate which order appears first.
    return [cases[i] for i in (0, 7, 3, 8, 4, 1, 6, 2, 9, 5)]


def run_wsp():
    import hashlib
    import json
    import sys
    import time
    import re
    import uuid
    from datetime import datetime, timezone
    from pathlib import Path

    if "google.colab" not in sys.modules or not all(k in globals() for k in
            ("sutra_model", "tok", "report", "torch")):
        raise RuntimeError("Original 004 kernel required. Stop without reloading.")
    from google.colab import files
    model = sutra_model
    parent = report["run_id"]
    if not re.fullmatch("[a-f0-9]{32}", parent):
        raise RuntimeError("Invalid parent ID")
    source = Path("/content") / f"004-{parent}.json"
    raw = source.read_bytes()
    base = json.loads(raw)
    if (not re.fullmatch("[a-f0-9]{32}", parent) or base["run_id"] != parent
            or base["status"] != "inference_ok" or base["stage"] != "complete"
            or base["model"] != "Qwen/Qwen3.5-9B" or not base["nf4_double_fp16"]
            or base["revision"] != "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
            or base["template_sha256"] != hashlib.sha256(tok.get_chat_template().encode()).hexdigest()
            or model.training or getattr(model, "peft_config", None)
            or not getattr(model, "is_loaded_in_4bit", False)
            or not torch.cuda.is_available() or torch.cuda.get_device_name() != base["device"]
            or not all(p.is_cuda for p in model.parameters())):
        raise RuntimeError("Unexpected parent, model, device or tokenizer. Stop.")
    # Version counters catch ordinary in-place updates, not every possible mutation.
    def versions():
        return [(name, id(p), None if torch.is_inference(p) else p._version)
                for name, p in model.named_parameters()]

    before = versions()
    if not before or any(v is None for _, _, v in before):
        raise RuntimeError("No reliable version counters. Stop without changing weights.")
    cases = order_cases()
    opts = dict(max_new_tokens=256, do_sample=False, num_beams=1, use_cache=True)
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tok.eos_token_id
    eos = eos if isinstance(eos, (list, tuple)) else [eos]
    close_ids = tok.encode("</think>", add_special_tokens=False)
    if len(close_ids) != 1 or tok.decode(close_ids) != "</think>":
        raise RuntimeError("Check reasoning delimiter.")
    uid = uuid.uuid4().hex
    out = Path("/content") / f"WSP-004-{uid}.json"
    data = dict(schema="WSP-004-v1", run_id=uid, utc=datetime.now(timezone.utc).isoformat(),
                parent=parent, parent_sha256=hashlib.sha256(raw).hexdigest(), revision=base["revision"],
                model=base["model"], device=base["device"], versions_004=base["versions"],
                template_sha256=base["template_sha256"], options=opts, rows=[], status="partial")
    print("Keep this run ID", uid, flush=True)

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(out)

    try:
        with torch.inference_mode():
            for case, order, first, question in cases:
                mode = False
                suffix = " Give only the integer as your final answer."
                data["active"] = [case, order]
                rendered = tok.apply_chat_template([dict(role="user", content=question + suffix)],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
                batch = tok(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
                n = batch.input_ids.shape[1]
                free = torch.cuda.mem_get_info()[0] / 2**30
                if n > 192 or free < 1.5:
                    raise RuntimeError("Input or free memory outside probe budget")
                torch.cuda.synchronize()
                start = time.monotonic()
                generated = model.generate(**batch, **opts)[0, n:]
                torch.cuda.synchronize()
                seconds = time.monotonic() - start
                ids = generated.tolist()
                row, final = summarize(ids, eos, close_ids[0], mode)
                answer = tok.decode(final, skip_special_tokens=True).strip()
                # Save only the final integer or a format flag. No reasoning transcript.
                row.update(case=case, order=order, first_number=first, thinking=mode, input_tokens=n, seconds=round(seconds, 3),
                           integer=extract_integer(answer, row["finish"]),
                           prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                           final_present=bool(answer), free_before_GiB=round(free, 3),
                           session_peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                           session_peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
                data["rows"].append(row)
                print(row, flush=True)
                save()
                if versions() != before:
                    raise RuntimeError("Parameter identity or version changed. Stop.")
                del generated, batch
        data.pop("active")
        data["status"] = "complete_pending_review"
    except Exception as exc:
        data["error_type"] = type(exc).__name__
        raise
    finally:
        data["parameter_versions_unchanged"] = versions() == before
        save()
        print(out, hashlib.sha256(out.read_bytes()).hexdigest())
        try:
            files.download(str(out))
        except Exception:
            print("Download the report from Colab Files.")


if __name__ == "__main__":
    run_wsp()

