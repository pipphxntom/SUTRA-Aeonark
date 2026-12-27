# Sutra ACT-003. One new cell in the original free private 004 GPU notebook.
# Conditional log scores of fixed continuations, without generation or edits.
def margin_cases():
    for split, groups in [
        ("anchor", [(5,(66,67,68)), (7,(71,73,75)), (6,(76,77,79))]),
        ("new", [(5,(31,32,33)), (7,(43,45,47)), (6,(52,53,55))]),
    ]:
        for d, nums in groups:
            digits = [n%d for n in nums]
            for n in nums:
                yield split,n,d,digits,[
                    f"When {n} is divided by {d}, is the remainder {v}? Answer only YES or NO."
                    for v in digits]


def contrast(n, d, digits, margins):
    i = digits.index(n%d)
    false = [m for k,m in enumerate(margins) if i != k]
    return dict(delta=margins[i]-sum(false)/2, strict_top=margins[i]>max(false))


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
    out = Path("/content") / f"ACT-003-{uid}.json"
    data = dict(schema="ACT-003-v1", run_id=uid, utc=datetime.now(timezone.utc).isoformat(),
                parent=parent, parent_sha256=hashlib.sha256(raw).hexdigest(), revision=base["revision"],
                model=base["model"], device=base["device"], template_sha256=base["template_sha256"],
                versions_004=base["versions"], metric="logP(YES)-logP(NO), bare uppercase, no EOS", thinking=False,
                status="partial", rows=[], planned=18)
    start = time.monotonic()

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(out)

    labels = ("YES","NO")
    candidates = [tok.encode(s, add_special_tokens=False) for s in labels]
    if any(not 1<=len(ids)<=6 or tok.decode(ids)!=s for ids,s in zip(candidates,labels)):
        raise RuntimeError("Unexpected answer encoding")
    data["candidate_ids"] = candidates

    def score(ids, answer):
        # Causal shift. Only positions predicting fixed answer tokens enter the score.
        if time.monotonic()-start > 180 or torch.cuda.mem_get_info()[0] < 2*2**30:
            raise RuntimeError("Time or memory guard")
        tokens = torch.tensor([ids+answer[:-1]], device="cuda", dtype=torch.long)
        result = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                       use_cache=False, return_dict=True)
        if result.logits.shape[1] != tokens.shape[1]:
            raise RuntimeError("Incomplete logits")
        logits = result.logits[0,len(ids)-1:,:].float()
        values = logits.log_softmax(-1)[torch.arange(len(answer),device="cuda"),answer]
        if not torch.isfinite(values).all() or versions()!=before:
            raise RuntimeError("Invalid scores or parameter changes")
        return values.sum().item()

    try:
        with torch.inference_mode():
            for split,n,d,digits,questions in margin_cases():
                scores, hashes, inputs = [], [], []
                for q in questions:
                    text = tok.apply_chat_template([dict(role="user",content=q)], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
                    ids = tok.encode(text, add_special_tokens=False)
                    if len(ids)!=34:
                        raise RuntimeError("Expected ACT-002 prompt size")
                    inputs.append(ids)
                    hashes.append(hashlib.sha256(text.encode()).hexdigest())
                    scores.append([score(ids,answer) for answer in candidates])
                if any([j for j in range(34) if inputs[a][j]!=inputs[b][j]] != [17]
                       for a,b in [(0,1),(0,2),(1,2)]):
                    raise RuntimeError("Token alignment changed")
                replay = [score(inputs[0],answer) for answer in candidates]
                margins = [yes-no for yes,no in scores]
                data["rows"].append(dict(split=split,n=n,divisor=d,digits=digits,hashes=hashes,
                    log_scores=scores,replay=replay,margins=margins,**contrast(n,d,digits,margins),
                    elapsed_s=time.monotonic()-start,session_peak_GiB=torch.cuda.max_memory_allocated()/2**30))
                save()
                print(len(data["rows"]), "/ 18", split, flush=True)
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

