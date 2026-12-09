from types import SimpleNamespace
from pathlib import Path
import pytest
from local_llm_server import dwarfstar_backend as d

def headers(*, shards=1, mixed=False, fused=False):
    meta={"general.architecture":"qwen4exp","qwen4exp.embedding_length":2048,
          "qwen4exp.expert_count":256,"qwen4exp.expert_used_count":8,
          "qwen4exp.block_count":41,"qwen4exp.nextn_predict_layers":1}
    rows=[SimpleNamespace(name="per_layer_token_embd.weight",dims=(128,160003584),kind=30,nbytes=40960917504)]
    for layer in range(41):
        for role in ("gate","up","down"):
            rows.append(SimpleNamespace(name=f"blk.{layer}.ffn_{role}_exps.weight",
                dims=(512,2048,256) if role=="down" else (2048,512,256),
                kind=14 if mixed and layer==0 and role=="down" else 12,nbytes=1))
    if fused:rows.append(SimpleNamespace(name="blk.0.ffn_gate_up_exps.weight",kind=12,dims=(2048,1024,256),nbytes=1))
    return [SimpleNamespace(metadata=meta,tensors=rows if i==0 else [],file_bytes=1000) for i in range(shards)]

def test_documented_shape_not_arbitrary_ud():
    assert d.describe_headers(headers())["metadata_eligible"]
    for kw in ({"mixed":True},{"shards":2},{"fused":True}):
        report=d.describe_headers(headers(**kw))
        assert not report["metadata_eligible"]
        assert not report["load_authorized"]

def test_fixed_private_upstream_command():
    cfg={"model_path":"/tmp/local.gguf","dwarfstar_port":8094,"ctx_size":1024,
         "dwarfstar_mtp":True,"dwarfstar_cache_gib":4,"dwarfstar_prefill_chunk":256}
    cmd=d.command(cfg,Path("/tmp/ds4"),Path("/tmp/ds4/ds4-server"))
    assert cmd==["/tmp/ds4/ds4-server","--chdir","/tmp/ds4","-m","/tmp/local.gguf",
        "--host","127.0.0.1","--port","8094","--ctx","1024","--ssd-streaming","--nothink",
        "--ssd-streaming-cache-experts","4GB","--prefill-chunk","256","--mtp"]
    with pytest.raises(ValueError):d.command(cfg|{"dwarfstar_cache_gib":0},Path("/tmp"),Path("/tmp/ds4"))

def test_no_discount_no_start_without_admission(monkeypatch):
    cfg={"model_path":"/tmp/local.gguf","ctx_size":1024,"resource_backend_overhead_bytes":100,
         "resource_context_cache_bytes":100,"resource_safety_margin_bytes":100}
    monkeypatch.setattr(d,"inspect_model",lambda _:d.describe_headers(headers()))
    monkeypatch.setattr(d,"verified_receipt_for_config",lambda _:SimpleNamespace(size_bytes=1000,sha256="a"*64))
    assert d.prepare_admission(cfg)["metadata_eligible"]
    assert cfg["resource_model_weights_bytes"]==1000
    assert cfg["no_download"]
    with pytest.raises(ValueError,match="replacement"):d.prepare_admission(cfg|{"resource_estimate_bytes":1})
    with pytest.raises(ValueError,match="actual ResourceManager"):d.DwarfStarEngine(cfg)

def test_openai_request_reuses_transport(monkeypatch):
    engine=d.DwarfStarEngine.__new__(d.DwarfStarEngine)
    monkeypatch.setattr(d.LlamaServerEngine,"_request",lambda self,payload,stream:(payload,stream))
    msg=[{"role":"user","content":"public fixture"}]
    original={"messages":msg,"model":"korgis-alias","enable_thinking":True}
    out,stream=engine._request(original,stream=True)
    assert out=={"messages":msg,"model":d.MODEL_ALIAS,"think":True}
    assert stream and original["enable_thinking"]
    with pytest.raises(ValueError):engine._request(original|{"tools":[]},stream=False)
    with pytest.raises(ValueError):engine._request({"messages":[{"role":"user","content":[{"type":"image_url"}]}]},stream=False)
