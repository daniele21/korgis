"""Pinned original DwarfStar backend; no reimplementation of native kernels.

Initial conservative admission and metadata eligibility, not device qualification.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from .artifact_identity import sha256_file
from .artifact_verification import verified_receipt_for_config
from .engine import LlamaServerEngine
from .gguf_metadata import bundle_headers
from .process import ManagedProcess

REVISION = "807d81acad0eef16bf07fd2b15bc2c502b68e5e3"
MODEL_ALIAS = "qwen4-35b-a3b"
KEYS = {"qwen4exp.embedding_length", "qwen4exp.expert_count",
        "qwen4exp.expert_used_count", "qwen4exp.block_count",
        "qwen4exp.nextn_predict_layers"}
ROUTED = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
logger = logging.getLogger("local-llm.dwarfstar")


def describe_headers(headers):
    """Conservative documented 35B layout subset, not a loader oracle."""
    meta = headers[0].metadata
    tensors = {t.name:t for h in headers for t in h.tensors}
    issues = []
    expected = {"general.architecture":"qwen4exp", "qwen4exp.embedding_length":2048,
                "qwen4exp.expert_count":256, "qwen4exp.expert_used_count":8,
                "qwen4exp.block_count":41, "qwen4exp.nextn_predict_layers":1}
    if any(meta.get(k)!=v for k,v in expected.items()):
        issues.append("qwen4_35b_shape_mismatch")
    table=tensors.get("per_layer_token_embd.weight")
    if not table or table.kind!=30 or table.dims!=(128,160003584):
        issues.append("bf16_ngram_layout_mismatch")
    wanted={f"blk.{layer}.ffn_{role}_exps.weight":role
            for layer in range(41) for role in ("gate","up","down")}
    found={name:t for name,t in tensors.items() if ROUTED.fullmatch(name)}
    if set(found)!=set(wanted) or any(t.dims!=((512,2048,256) if wanted[n]=="down" else (2048,512,256))
            for n,t in found.items() if n in wanted):
        issues.append("separate_routed_geometry_mismatch")
    kinds={t.kind for t in found.values()}
    if kinds=={12}: format_name="routed_q4_k_bf16"
    elif kinds=={30}: format_name="bf16"
    else:
        format_name="unqualified"
        issues.append("mixed_or_unsupported_expert_quantization")
    if any(t.kind not in (0,30) for n,t in tensors.items() if n not in found):
        issues.append("non_routed_quantization_unqualified")
    if len(headers) not in ((1,3) if format_name=="bf16" else (1,)):
        issues.append("shard_layout_unqualified")
    if any("ffn_gate_up_exps.weight" in n for n in tensors):
        issues.append("fused_gate_up_unqualified")
    return {"schema":"korgis-dwarfstar-preflight/v1","upstream_revision":REVISION,
            "metadata_eligible":not issues,"reasons":issues,"format":format_name,
            "shard_count":len(headers),"tensor_count":len(tensors),
            "routed_tensor_count":len(found),"routed_ggml_types":sorted(kinds),
            "artifact_file_bytes":sum(h.file_bytes for h in headers),
            "ngram_payload_bytes":table.nbytes if table else None,
            "load_authorized":False,"physical_qualification":False}


def inspect_model(path):
    try:
        return describe_headers(bundle_headers(Path(path).expanduser(),KEYS))
    except (OSError,ValueError,TypeError):
        return {"schema":"korgis-dwarfstar-preflight/v1","upstream_revision":REVISION,
                "metadata_eligible":False,"reasons":["invalid_or_missing_local_gguf"],
                "load_authorized":False,"physical_qualification":False}


def prepare_admission(cfg):
    """Use existing ResourceManager standard envelope; no inferred discount."""
    if cfg.get("resource_admission_profile","standard")!="standard":
        raise ValueError("DwarfStar requires standard admission")
    if (cfg.get("multimodal") or cfg.get("mmproj_path") or cfg.get("force_json")
            or cfg.get("allow_remote_media") or cfg.get("max_concurrent_requests",1)!=1
            or set(cfg.get("modalities",["text"]))!={"text"}
            or set(cfg.get("input_modalities",["text"]))!={"text"}
            or set(cfg.get("output_modalities",["text"]))!={"text"}
            or cfg.get("features")):
        raise ValueError("DwarfStar initial adapter requires single-session plain text")
    if type(cfg.get("ctx_size")) is not int or not 128<=cfg["ctx_size"]<=8192:
        raise ValueError("DwarfStar initial context must be 128–8192")
    if cfg.get("resource_estimate_bytes") is not None:
        raise ValueError("DwarfStar does not accept a replacement resident estimate")
    for key in ("resource_backend_overhead_bytes","resource_context_cache_bytes",
                "resource_safety_margin_bytes"):
        if type(cfg.get(key)) is not int or cfg[key]<=0:
            raise ValueError("DwarfStar requires explicit positive envelope components")
    report=inspect_model(cfg.get("model_path",""))
    if not report["metadata_eligible"]:
        raise ValueError("DwarfStar metadata ineligible: "+",".join(report["reasons"]))
    receipt=verified_receipt_for_config(cfg)
    if (receipt is None or receipt.size_bytes!=report["artifact_file_bytes"]
            or (cfg.get("artifact_sha256") is not None and cfg["artifact_sha256"]!=receipt.sha256)):
        raise ValueError("DwarfStar requires matching verified local artifact receipt")
    cfg["resource_model_weights_bytes"]=max(report["artifact_file_bytes"],cfg.get("resource_model_weights_bytes") or 0)
    cfg["no_download"]=True
    return report


def checked_binary(cfg):
    if platform.system()!="Darwin" or platform.machine()!="arm64":
        raise ValueError("DwarfStar initial backend requires Apple Silicon")
    root_value=cfg.get("dwarfstar_root")
    digest=cfg.get("dwarfstar_binary_sha256")
    if not root_value or not isinstance(digest,str) or not re.fullmatch(r"[a-f0-9]{64}",digest):
        raise ValueError("DwarfStar requires pinned local build and executable digest")
    root=Path(root_value).expanduser().resolve()
    binary=root/"ds4-server"
    def git(*args):
        return subprocess.check_output(["git","-C",str(root),*args],text=True,timeout=10).strip()
    if git("rev-parse","HEAD")!=REVISION or git("status","--porcelain","--untracked-files=no"):
        raise ValueError("DwarfStar checkout differs from pinned upstream")
    expected=set(git("ls-files","metal").splitlines())
    actual={str(f.relative_to(root)) for f in (root/"metal").glob("*.metal")}
    if not actual or not actual<=expected or any((root/name).is_symlink() for name in actual):
        raise ValueError("DwarfStar Metal source inventory differs")
    if binary.is_symlink() or not binary.is_file() or not os.access(binary,os.X_OK) or sha256_file(binary)!=digest:
        raise ValueError("DwarfStar executable identity mismatch")
    return root,binary


def command(cfg,root,binary):
    port=cfg.get("dwarfstar_port")
    if type(port) is not int or not 1<=port<=65535:
        raise ValueError("invalid private DwarfStar port")
    cmd=[str(binary),"--chdir",str(root),"-m",str(Path(cfg["model_path"]).expanduser().absolute()),
         "--host","127.0.0.1","--port",str(port),"--ctx",str(cfg["ctx_size"]),
         "--ssd-streaming","--nothink"]
    cache=cfg.get("dwarfstar_cache_gib")
    chunk=cfg.get("dwarfstar_prefill_chunk")
    if cache is not None:
        if type(cache) is not int or not 1<=cache<=32:raise ValueError("invalid DwarfStar expert budget")
        cmd+=["--ssd-streaming-cache-experts",f"{cache}GB"]
    if chunk is not None:
        if type(chunk) is not int or not 1<=chunk<=cfg["ctx_size"]:raise ValueError("invalid DwarfStar prefill chunk")
        cmd+=["--prefill-chunk",str(chunk)]
    mtp=cfg.get("dwarfstar_mtp",False)
    if type(mtp) is not bool:raise ValueError("invalid DwarfStar MTP setting")
    if mtp:cmd.append("--mtp")
    return cmd


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


class DwarfStarEngine(LlamaServerEngine):
    """Reuse Korgis's managed chat/SSE and lifecycle contract."""
    backend="dwarfstar"
    execution_isolation="subprocess"

    def __init__(self,cfg:dict[str,Any]):
        prepare_admission(cfg)
        admission=cfg.get("resource_admission") or {}
        if admission.get("decision")!="admit" or admission.get("profile")!="standard":
            raise ValueError("DwarfStar requires actual ResourceManager admission")
        from .runtime_admission import estimated_runtime_load_bytes
        if admission.get("estimate_bytes")!=estimated_runtime_load_bytes(cfg):
            raise ValueError("DwarfStar admission estimate mismatch")
        self.cfg=cfg
        self.model_path=Path(cfg["model_path"]).expanduser()
        self.mmproj_path=None
        root,self.binary=checked_binary(cfg)
        self.port=cfg["dwarfstar_port"]
        self.host="127.0.0.1"
        self.base_url=f"http://{self.host}:{self.port}"
        self.backend_version=f"{REVISION}@sha256:{cfg['dwarfstar_binary_sha256']}"
        self.backend_compatibility_profile="pinned-qwen4-35b-experimental"
        self._opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
        env={k:os.environ[k] for k in ("PATH","HOME","TMPDIR","LANG","LC_ALL") if k in os.environ}
        self.process=ManagedProcess(command(cfg,root,self.binary),name="dwarfstar",logger=logger,env=env)
        try:
            self.process.start()
            self.process.wait_ready(self._is_ready,timeout=float(cfg.get("startup_timeout") or 600))
        except BaseException:
            self.process.close()
            self.process=None
            raise

    def _open_http(self,request,*,timeout):
        return self._opener.open(request,timeout=timeout)

    def _is_ready(self):
        pid=self.process.backend_pid() if self.process else None
        if not pid:return False
        result=subprocess.run(["/usr/sbin/lsof","-nP","-a","-p",str(pid),
            f"-iTCP:{self.port}","-sTCP:LISTEN","-F","n"],capture_output=True,text=True,timeout=3)
        if result.returncode or f"n127.0.0.1:{self.port}" not in result.stdout.splitlines():return False
        with self._open_http(self.base_url+"/v1/models",timeout=2) as response:
            data=json.loads(response.read(1024*1024))
            return response.status==200 and any(m.get("id")==MODEL_ALIAS for m in data.get("data",[]))

    def _request(self,payload,*,stream):
        kwargs=dict(payload)
        if any(k in kwargs for k in ("tools","tool_choice","response_format","chat_template_kwargs","images")):
            raise ValueError("DwarfStar tools, structured output and media are not qualified")
        if not isinstance(kwargs.get("messages"),list) or any(
                not isinstance(m,dict) or m.get("role") not in ("system","user","assistant")
                or not isinstance(m.get("content"),str) for m in kwargs["messages"]):
            raise ValueError("DwarfStar requires plain-text chat messages")
        thinking=kwargs.pop("enable_thinking",False)
        if type(thinking) is not bool:raise ValueError("invalid thinking control")
        kwargs["think"]=thinking
        kwargs["model"]=MODEL_ALIAS
        return super()._request(kwargs,stream=stream)


def main():
    parser=argparse.ArgumentParser(description="Metadata-only DwarfStar Qwen4 eligibility")
    parser.add_argument("model",type=Path)
    args=parser.parse_args()
    result=inspect_model(args.model)
    print(json.dumps(result,indent=2))
    return 0 if result["metadata_eligible"] else 2


if __name__=="__main__":
    raise SystemExit(main())
