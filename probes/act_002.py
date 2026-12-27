# Sutra ACT-002. One new cell in the original private free 004 GPU session.
# Same question format throughout. No reload, training or modification.
def activation_cases():
    for d, nums in [(5,(66,67,68)), (7,(71,73,75)), (6,(76,77,79))]:
        digits = [n%d for n in nums]
        for n in nums:
            yield n, d, digits, [
                f"When {n} is divided by {d}, is the remainder {v}? Answer only YES or NO."
                for v in digits]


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
    out = Path("/content") / f"ACT-002-{uid}.json"
    data = dict(schema="ACT-002-v1", run_id=uid, utc=datetime.now(timezone.utc).isoformat(),
                parent=parent, parent_sha256=hashlib.sha256(raw).hexdigest(), revision=base["revision"],
                model=base["model"], device=base["device"], template_sha256=base["template_sha256"],
                versions_004=base["versions"], position="last_prompt_token", thinking=False,
                status="partial", rows=[], planned=9, max_new_tokens=16, do_sample=False)
    start = time.monotonic()

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(out)

    def measure(q, generate=True):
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
        del result, states
        label = finish = None
        if generate:
            seq = model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=16,
                                 use_cache=True)[0,len(ids):].tolist()
            eos = model.generation_config.eos_token_id
            if eos is None:
                eos = tok.eos_token_id
            stop = bool(seq and seq[-1] in (eos if isinstance(eos,(list,tuple)) else [eos]))
            finish = "eos" if stop else "length" if len(seq)==16 else "other"
            answer = tok.decode(seq, skip_special_tokens=True).strip().upper()
            if stop and answer in ("YES","NO"):
                label = answer
            if versions() != before:
                raise RuntimeError("Parameter counter changed")
        return ids, hashlib.sha256(text.encode()).hexdigest(), vectors.double(), label, finish

    def distance(x,y):
        return (1-torch.nn.functional.cosine_similarity(x,y,dim=1)).clamp(0,2).tolist()

    try:
        with torch.inference_mode():
            signature = None
            for i,(n,d,digits,questions) in enumerate(activation_cases()):
                runs = [measure(q) for q in questions]
                replay = measure(questions[0], False)
                if replay[:2] != runs[0][:2]:
                    raise RuntimeError("Replay mismatch")
                pairs = []
                for a,b in ((0,1),(0,2),(1,2)):
                    x,y = runs[a][0],runs[b][0]
                    diff = [j for j in range(len(x)) if x[j]!=y[j]] if len(x)==len(y) else []
                    if len(diff)!=1 or diff[0]==len(x)-1:
                        raise RuntimeError("Claim-token mismatch")
                    if signature is None:
                        signature = (len(x),diff[0])
                    if signature != (len(x),diff[0]):
                        raise RuntimeError("Unmatched token positions")
                    pairs.append(dict(indices=[a,b], distances=distance(runs[a][2],runs[b][2])))
                data["rows"].append(dict(n=n, divisor=d, digits=digits, pairs=pairs,
                    input_tokens=signature[0], changed_index=signature[1],
                    hashes=[r[1] for r in runs]+[replay[1]], labels=[r[3] for r in runs],
                    finish=[r[4] for r in runs], replay=distance(runs[0][2],replay[2]),
                    elapsed_s=time.monotonic()-start, session_peak_GiB=torch.cuda.max_memory_allocated()/2**30))
                save()
                print(i+1, "/ 9", data["rows"][-1]["labels"], flush=True)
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

