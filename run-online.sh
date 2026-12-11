#!/bin/bash
set -eu
variant=$1
python - "$variant" <<'PY'
import pathlib, sys, yaml
p=pathlib.Path('/work/vllm_omni/deploy/qwen3_tts.yaml')
cfg=yaml.safe_load(p.read_text())
for stage in cfg['stages']:
    stage['max_num_seqs']=2
    stage['enforce_eager']=True
cfg['stages'][0].setdefault('additional_config',{})['emit_every_step']=sys.argv[1]=='candidate'
pathlib.Path('/tmp/qwen3-tts-rs117.yaml').write_text(yaml.safe_dump(cfg))
PY
python -c 'from vllm_omni.entrypoints.cli.main import main; main()' serve /model --omni --trust-remote-code --deploy-config /tmp/qwen3-tts-rs117.yaml --served-model-name rs117 --host 127.0.0.1 --port 8117 >"/out/server-$variant.log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
    if curl --max-time 2 -sf http://127.0.0.1:8117/health >/dev/null; then
        python /out/online_probe.py "$variant" >"/out/online-$variant.jsonl"
        exit 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then tail -32 "/out/server-$variant.log"; exit 1; fi
    sleep 4
done
tail -32 "/out/server-$variant.log"
exit 1
