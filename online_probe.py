import hashlib
import json
import pathlib
import time
import sys
import urllib.request
import wave

from prometheus_client.parser import text_string_to_metric_families

variant = sys.argv[1]
root = pathlib.Path("/out")
url = "http://127.0.0.1:8117"
text = "The quick brown fox jumps over the lazy dog."

def metrics():
    with urllib.request.urlopen(url + "/metrics", timeout=30) as response:
        families = text_string_to_metric_families(response.read().decode())
        return {
            sample.name: sample.value
            for family in families for sample in family.samples
            if sample.labels.get("stage") == "0" and sample.labels.get("replica") == "0"
            and sample.name in {
                "vllm:generation_tokens_total", "vllm:inter_token_latency_seconds_count",
                "vllm:time_to_first_token_seconds_sum", "vllm:e2e_request_latency_seconds_sum",
            }
        }

for idx in range(3):
    before = metrics()
    body = {"model":"rs117", "input":text, "voice":"vivian", "response_format":"wav", "seed":117}
    req = urllib.request.Request(url + "/v1/audio/speech", data=json.dumps(body).encode(),
                                 headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=360) as response:
        path = root / f"{variant}-{idx}.wav"
        path.write_bytes(response.read())
    for _ in range(100):
        after = metrics()
        key = "vllm:generation_tokens_total"
        if key in after and after[key] > before.get(key, 0):
            break
        time.sleep(0.05)
    else:
        raise RuntimeError(f"Talker counters did not advance: before={before} after={after}")
    delta = {k:round(after[k]-before.get(k,0),6) for k in after}
    with wave.open(str(path)) as wav:
        payload = wav.readframes(wav.getnframes())
        assert payload and any(payload)
        result = dict(variant=variant,idx=idx,status=response.status,nframes=wav.getnframes(),
                      rate=wav.getframerate(),pcm_sha256=hashlib.sha256(payload).hexdigest(),metrics=delta)
    print(json.dumps(result), flush=True)
