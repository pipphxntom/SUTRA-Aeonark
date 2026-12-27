# Sutra LAT-002. One new cell in the original free private 004 T4 session.
# Synthetic fixed-work benchmark. No training, model download or output scoring.
LENGTHS = (64, 256, 512)
STEPS = 24


def schedule():
    import itertools
    import random
    orders = list(itertools.permutations(LENGTHS))
    random.Random(1202).shuffle(orders)
    for block, order in enumerate([LENGTHS] + orders):
        # Even and odd permutations balance streamer order at every slot.
        parity = sum(x>y for i,x in enumerate(order) for y in order[i+1:]) % 2
        for slot, size in enumerate(order):
            first = (parity+slot)%2 == 0
            for track in (first,not first):
                yield block,slot,size,track


def render_prompt(tok, count):
    words = (" red"," blue"," green"," gold")
    filler = "".join(words[i%4] for i in range(count))
    text = "Colors:" + filler + "\nRepeat red blue green gold in order for ten lines."
    return tok.apply_chat_template([dict(role="user",content=text)], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def exact_lengths(tok):
    counts = {}
    base = len(tok.encode(render_prompt(tok,0),add_special_tokens=False))
    for size in LENGTHS:
        count = size-base
        for _ in range(6):
            if not 0<=count<=size:
                break
            actual = len(tok.encode(render_prompt(tok,count),add_special_tokens=False))
            if actual==size:
                counts[size] = count
                break
            count += size-actual
        if size not in counts:
            raise RuntimeError("Cannot build exact context. No benchmark started.")
    return counts


def summary(rows):
    from statistics import median
    result = {}
    for size in LENGTHS:
        main = [r for r in rows if r["block"] and r["input_tokens"]==size]
        streamed = [r for r in main if r["streamed"]]
        plain = [r for r in main if not r["streamed"]]
        if streamed and plain:
            result[str(size)] = dict(streamed_calls=len(streamed), plain_calls=len(plain),
                median_first_ms=median(r["token_ms"][0] for r in streamed),
                median_streamed_decode_tps=median(r["decode_tps"] for r in streamed),
                median_plain_total_ms=median(r["total_ms"] for r in plain))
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
    out = Path("/content") / f"LAT-002-{uid}.json"
    data = dict(schema="LAT-002-v1", run_id=uid, utc=datetime.now(timezone.utc).isoformat(),
                parent=parent, parent_sha256=hashlib.sha256(raw).hexdigest(), revision=base["revision"],
                model=base["model"], device=base["device"], template_sha256=base["template_sha256"],
                versions_004=base["versions"], seed=1202, min_new_tokens=STEPS, max_new_tokens=STEPS, do_sample=False, use_cache=True, thinking=False,
                status="partial", rows=[], planned=42)
    start = time.monotonic()

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(out)

    clock = time.perf_counter
    counts = exact_lengths(tok)
    data["filler_words"] = counts
    data["cuda_name"] = torch.cuda.get_device_name()
    data["torch_version"] = str(torch.__version__)
    data["transformers_version"] = sys.modules["transformers"].__version__

    class Timing:
        def __init__(self):
            self.events = []

        def put(self,value):
            self.events.append((clock(),value.numel(),value.device.type))

        def end(self):
            pass

    try:
        with torch.inference_mode():
            for block,slot,size,track in schedule():
                data["active"] = [block,slot,size,track]
                if time.monotonic()-start > 240 or torch.cuda.mem_get_info()[0] < 2*2**30:
                    raise RuntimeError("Time or memory guard. Keep partial report.")
                stream = Timing() if track else None
                torch.cuda.synchronize()
                t0 = clock()
                text = render_prompt(tok,counts[size])
                batch = tok(text,add_special_tokens=False,return_tensors="pt").to("cuda")
                if batch.input_ids.shape[1]!=size:
                    raise RuntimeError("Unexpected input length")
                torch.cuda.synchronize()
                t1 = clock()
                output = model.generate(**batch,do_sample=False,num_beams=1,use_cache=True,
                                        min_new_tokens=STEPS,max_new_tokens=STEPS,streamer=stream)
                torch.cuda.synchronize()
                t2 = clock()
                ids = output[0,size:].tolist()
                tok.decode(ids,skip_special_tokens=True)
                t3 = clock()
                if len(ids)!=STEPS or versions()!=before:
                    raise RuntimeError("Length or parameter mismatch")
                times = []
                speed = None
                if track:
                    events = stream.events
                    if events and events[0][1]==size:
                        events = events[1:]
                    if len(events)!=STEPS or any(k!=1 or dev!="cpu" for _,k,dev in events):
                        raise RuntimeError("Token timing alignment")
                    times = [(t-t1)*1000 for t,_,_ in events]
                    speed = 1000*(STEPS-1)/(times[-1]-times[0])
                data["rows"].append(dict(block=block,slot=slot,streamed=track,
                    input_tokens=size,tokens=len(ids),token_ms=times,decode_tps=speed,
                    prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    prep_ms=(t1-t0)*1000,generate_ms=(t2-t1)*1000,total_ms=(t3-t0)*1000,
                    elapsed_s=time.monotonic()-start,session_peak_GiB=torch.cuda.max_memory_allocated()/2**30))
                del output,batch
                save()
                print(len(data["rows"]), "/ 42",size,"stream" if track else "plain",round((t3-t0)*1000),"ms",flush=True)
        data.pop("active")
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

