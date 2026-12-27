# Sutra LAT-001. Paste in ONE new cell in the existing free private 004 T4.
# Local inference timings only. No weight downloads, edits, training or network calls to a model.
def schedule():
    import random
    rng = random.Random(1101)
    arms = ["direct","compute"]
    yield from (("warmup",70,5,0,a,True) for a in arms)
    cases = []
    for d,start in [(5,80),(6,84),(7,91)]:
        for j in range(4):
            for shift in (0,1):
                cases.append((start+j,d,(j+shift)%4,(j+shift+d)%2))
    rng.shuffle(cases)
    for n,d,c,k in cases:
        for arm in arms[::1 if k==0 else -1]:
            yield "main",n,d,c,arm,True
    # Matched uninstrumented end-of-run checks, separate from the main sample.
    for n,d,c in [(80,5,0),(85,6,2),(93,7,2),(83,5,0)]:
        for arm in arms:
            yield "plain",n,d,c,arm,False


def question(n,d,c,arm):
    stem = f"When {n} is divided by {d}, is the remainder {c}? "
    return stem + ("Answer only YES or NO." if arm=="direct" else
                   "Write the actual remainder as one digit, then a space, then YES or NO. Nothing else.")


def parse(text,arm):
    import re
    match = re.fullmatch(r"([0-9])\s+(YES|NO)" if arm=="compute" else r"(YES|NO)",
                         text.strip().upper())
    if not match:
        return None,None
    return (int(match[1]),match[2]) if arm=="compute" else (None,match[1])


def summary(rows):
    from statistics import median
    result = {}
    for arm in ("direct","compute"):
        group = [r for r in rows if r["phase"]=="main" and r["arm"]==arm]
        if group:
            result[arm] = dict(n=len(group),correct=sum(r["correct"] for r in group),
                invalid=sum(r["label"] is None for r in group),
                median_total_ms=median(r["total_ms"] for r in group),
                median_first_ms=median(r["token_ms"][0] for r in group))
    return result


def run_latency():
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
    out = Path("/content") / f"LAT-001-{uid}.json"
    data = dict(schema="LAT-001-v1", run_id=uid, utc=datetime.now(timezone.utc).isoformat(),
                parent=parent, parent_sha256=hashlib.sha256(raw).hexdigest(), revision=base["revision"],
                model=base["model"], device=base["device"], template_sha256=base["template_sha256"],
                versions_004=base["versions"], seed=1101, max_new_tokens=24, do_sample=False, use_cache=True, thinking=False,
                status="partial", rows=[], planned=58)
    start = time.monotonic()

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(out)

    clock = time.perf_counter
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tok.eos_token_id
    eos = eos if isinstance(eos,(list,tuple)) else [eos]

    class Timing:
        def __init__(self):
            self.events = []

        def put(self,value):
            self.events.append((clock(),value.numel(),value.device.type))

        def end(self):
            pass

    try:
        with torch.inference_mode():
            for phase,n,d,c,arm,track in schedule():
                if time.monotonic()-start>240 or torch.cuda.mem_get_info()[0]<2*2**30:
                    raise RuntimeError("Time or memory guard. Save partial report.")
                q = question(n,d,c,arm)
                stream = Timing() if track else None
                torch.cuda.synchronize()
                t0 = clock()
                rendered = tok.apply_chat_template([dict(role="user",content=q)],tokenize=False,
                                                   add_generation_prompt=True,enable_thinking=False)
                batch = tok(rendered,add_special_tokens=False,return_tensors="pt").to("cuda")
                size = batch.input_ids.shape[1]
                if not 1<size<=96:
                    raise RuntimeError("Input budget")
                torch.cuda.synchronize()
                t1 = clock()
                output = model.generate(**batch,do_sample=False,num_beams=1,use_cache=True,
                                        max_new_tokens=24,streamer=stream)
                torch.cuda.synchronize()
                t2 = clock()
                ids = output[0,size:].tolist()
                answer = tok.decode(ids,skip_special_tokens=True).strip()
                t3 = clock()
                if not ids or versions()!=before:
                    raise RuntimeError("Empty output or parameter changes")
                finish = "eos" if ids[-1] in eos else "length" if len(ids)==24 else "other"
                digit,label = parse(answer,arm) if finish=="eos" else (None,None)
                times = []
                visible = verdict = None
                if track:
                    events = stream.events
                    if events and events[0][1]==size:
                        events = events[1:]
                    if len(events)!=len(ids) or any(k!=1 or dev!="cpu" for _,k,dev in events):
                        raise RuntimeError("Token timing alignment")
                    times = [(t-t1)*1000 for t,_,_ in events]
                    for i,ms in enumerate(times,1):
                        text = tok.decode(ids[:i],skip_special_tokens=True).strip()
                        if text and visible is None:
                            visible = ms
                        if label and parse(text,arm)==(digit,label) and verdict is None:
                            verdict = ms
                data["rows"].append(dict(phase=phase,n=n,divisor=d,claim=c,arm=arm,
                    prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                    input_tokens=size,tokens=len(ids),finish=finish,label=label,digit=digit,
                    correct=label==("YES" if n%d==c else "NO"),
                    prep_ms=(t1-t0)*1000,generate_ms=(t2-t1)*1000,total_ms=(t3-t0)*1000,
                    token_ms=times,first_visible_ms=visible,verdict_ms=verdict,
                    elapsed_s=time.monotonic()-start,session_peak_GiB=torch.cuda.max_memory_allocated()/2**30))
                del output,batch
                save()
                print(len(data["rows"]), "/ 58",phase,arm,label,round((t3-t0)*1000),"ms",flush=True)
        data["status"] = "complete_pending_review"
    except Exception as exc:
        data["error_type"] = type(exc).__name__
        raise
    finally:
        data["parameter_versions_unchanged"] = versions()==before
        data["summary"] = summary(data["rows"])
        save()
        print(data["summary"])
        print(out, hashlib.sha256(out.read_bytes()).hexdigest())
        try:
            files.download(str(out))
        except Exception:
            print("Save the JSON from Colab Files.")


if __name__ == "__main__":
    run_latency()

