# Sutra ACT-001. One new cell in the original private free 004 GPU session.
# Read-only. Compare last prompt position across paired prompts. No model reload.
def activation_cases():
    # Within each pair, the two digits exchange true/false roles across dividends.
    for divisor, left, right in [(5,23,29), (7,46,51), (6,47,50), (5,44,62)]:
        for n, other in [(left,right),(right,left)]:
            for task in ("remainder","equality"):
                def prompt(x):
                    q = (f"When {n} is divided by {divisor}, is the remainder {x}?"
                         if task == "remainder" else f"Is {n%divisor} equal to {x}?")
                    return q + " Answer only YES or NO."
                yield n, divisor, task, prompt(n%divisor), prompt(other%divisor)


def run_activation():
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
    uid = uuid.uuid4().hex
    out = Path("/content") / f"ACT-001-{uid}.json"
    data = dict(schema="ACT-001-v1", run_id=uid, utc=datetime.now(timezone.utc).isoformat(),
                parent=parent, parent_sha256=hashlib.sha256(raw).hexdigest(), revision=base["revision"],
                model=base["model"], device=base["device"], template_sha256=base["template_sha256"],
                versions_004=base["versions"], position="last_prompt_token", thinking=False,
                status="partial", rows=[], planned=16)
    start = time.monotonic()

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(out)

    def measure(q):
        if time.monotonic()-start > 180 or torch.cuda.mem_get_info()[0] < 2*2**30:
            raise RuntimeError("Time or memory guard")
        text = tok.apply_chat_template([dict(role="user",content=q)], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        batch = tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
        ids = batch.input_ids[0].tolist()
        if not 0 < len(ids) <= 96:
            raise RuntimeError("Prompt budget")
        result = model(**batch, use_cache=False, output_hidden_states=True, return_dict=True)
        states = result.hidden_states
        if states is None or len(states) != 33:
            raise RuntimeError("Expected embedding and 32 hidden outputs")
        vectors = torch.stack([s[0,-1,:] for s in states]).float().cpu()
        if not torch.isfinite(vectors).all() or (vectors.norm(dim=1) == 0).any():
            raise RuntimeError("Invalid states")
        if versions() != before:
            raise RuntimeError("Parameter counter changed")
        return ids, hashlib.sha256(text.encode()).hexdigest(), vectors.double()

    def distance(x,y):
        return (1-torch.nn.functional.cosine_similarity(x,y,dim=1)).clamp(0,2).tolist()

    try:
        with torch.inference_mode():
            for i,(n,d,task,yes,no) in enumerate(activation_cases()):
                first,second = (yes,no) if (i//2+i)%2 == 0 else (no,yes)
                a,h,x = measure(first)
                b,j,y = measure(second)
                c,k,z = measure(first)
                if a != c or h != k or len(a)!=len(b) or sum(u!=v for u,v in zip(a,b))!=1 or a[-1]!=b[-1]:
                    raise RuntimeError("Expected one changed claim token and exact replay")
                data["rows"].append(dict(n=n, divisor=d, task=task, first_true=first==yes,
                    hashes=[h,j,k], input_tokens=len(a), changed=distance(x,y), replay=distance(x,z),
                    elapsed_s=time.monotonic()-start, session_peak_GiB=torch.cuda.max_memory_allocated()/2**30))
                save()
                print(i+1, "/ 16", task, flush=True)
        data["status"] = "complete_pending_review"
    except Exception as exc:
        data["error_type"] = type(exc).__name__
        raise
    finally:
        data["parameter_versions_unchanged"] = versions()==before
        save()
        print(out, hashlib.sha256(out.read_bytes()).hexdigest())
        try:
            files.download(str(out))
        except Exception:
            print("Save the JSON from Colab Files.")


if __name__ == "__main__":
    run_activation()

