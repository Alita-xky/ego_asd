"""12-26 m3: re-apply the old run's AVTrack patches (12-04 .. 12-07, recovered from transcripts) in their final state,
plus io.py without torchcodec (no aarch64 wheel for torch 2.10). Every patch asserts its anchor occurs exactly once."""
import os, sys
ROOT = sys.argv[1]


def sub(path, old, new, tag):
    p = os.path.join(ROOT, path); s = open(p).read()
    assert s.count(old) == 1, (tag, s.count(old)); s = s.replace(old, new); open(p, 'w').write(s); print('PATCHED', tag)


# (1) agent/__init__.py: sep / face agents optional (12-04)
open(os.path.join(ROOT, 'src/agent/__init__.py'), 'w').write('''"""Agent module with factory and registry (12-04 NPU port: separation / face agents optional)."""

from typing import Dict, Type

from omegaconf import DictConfig

from .base_agent import BaseAgent

try:
    from .sep_agent import SepAgent
except Exception:  # modelscope (MossFormer2) not importable here
    SepAgent = None
try:
    from .face_agent import FaceAgent
except Exception:  # deepface optional
    FaceAgent = None

AGENT_REGISTRY: Dict[str, Type[BaseAgent]] = {"base": BaseAgent}
if SepAgent is not None:
    AGENT_REGISTRY["sep"] = SepAgent
if FaceAgent is not None:
    AGENT_REGISTRY["face"] = FaceAgent


def get_agent(cfg: DictConfig) -> BaseAgent:
    """Create agent instance from config (cfg.agent.type)."""
    agent_type = cfg.agent.type
    if agent_type not in AGENT_REGISTRY:
        raise ValueError(f"Unknown agent type: {agent_type}. Available: {list(AGENT_REGISTRY.keys())}")
    return AGENT_REGISTRY[agent_type](cfg)


__all__ = ["BaseAgent", "FaceAgent", "SepAgent", "get_agent", "AGENT_REGISTRY"]
'''); print('PATCHED agent_init')

# (2) tracker.py: eager attention + hf32 off on NPU (12-04: sdpa gives wrong SAM3 logits on 910B2)
sub('src/skills/tracker.py',
    "    model = Sam3VideoModel.from_pretrained(model_id).to(device, dtype=dtype)\n",
    "    model = Sam3VideoModel.from_pretrained(model_id, attn_implementation=\"eager\").to(device, dtype=dtype)   # 12-04 NPU: sdpa path gives wrong logits\n"
    "    if str(device).startswith(\"npu\"):\n        import torch_npu  # noqa: F401\n        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False\n",
    'tracker_eager')
# (3) tracker.py: post-processing on CPU float32 (12-04: aclnnClamp fails on bf16 NPU tensors)
sub('src/skills/tracker.py',
    "            processed = processor.postprocess_outputs(\n                inference_session, model_outputs\n            )\n",
    """            if str(device).startswith("npu"):                     # 12-04 NPU: post-processing (clamp etc.) on CPU float32
                for attr in ("obj_id_to_mask", "obj_id_to_score", "obj_id_to_tracker_score"):
                    d = getattr(model_outputs, attr, None)
                    if isinstance(d, dict):
                        for k, v in list(d.items()):
                            if torch.is_tensor(v): d[k] = v.float().cpu()
            processed = processor.postprocess_outputs(
                inference_session, model_outputs
            )
""", 'tracker_cpu_post')

# (4) base_agent.py global window: downscaled + batched key frames (12-04), token cap + split-in-half retry (12-06)
old = """        key_frames = [frames[i] for i in valid_kf]

        # Prepare VLM input for global analysis
        vlm_input: List[dict] = [{"type": "text", "text": GLOBAL_WINDOW_PROMPT}]
        for frame in key_frames:
            vlm_input.append({"type": "image", "image": frame})

        raw_resp = self.vlm_model.chat(
            [{"role": "user", "content": vlm_input}], max_new_tokens=2048,
        )
        logger.info("Raw VLM response [global window]:\\n%s", raw_resp)
        parsed = parse_vlm_response(raw_resp)
        logger.info("Parsed VLM response [global window]:\\n%s", parsed)

        person_mapping = parsed["persons"]
"""
new = """        key_frames = [frames[i] for i in valid_kf]
        # 12-04 (our long EasyCom views: 100-400 key frames vs AVTrack's < 2 min clips): key frames are downscaled for the
        # global reasoner (AVT_GLOBAL_W px wide, default 480) and, above AVT_GLOBAL_MAXKF frames, grouped in batches whose
        # persons are then merged by one more VLM pass over one representative frame per batch-person.
        import os as _os
        GW = int(_os.environ.get("AVT_GLOBAL_W", 480)); MAXKF = int(_os.environ.get("AVT_GLOBAL_MAXKF", 120))
        small = []
        for f in key_frames:
            g = f.copy(); g.thumbnail((GW, GW)); small.append(g)

        def group(imgs: list) -> dict:
            vlm_input: List[dict] = [{"type": "text", "text": GLOBAL_WINDOW_PROMPT}]
            for frame in imgs:
                vlm_input.append({"type": "image", "image": frame})
            # 12-06: a valid answer takes ~12 tokens per frame; the cap (48 per frame) stops degenerate "0, 1, 2, ..." loops
            # early (EC_S02_R1: 8192 tokens, 25 min, truncated JSON), and an unparseable answer is retried on the two halves
            # of the batch (their persons go to the merge pass, or stay apart when this is the merge pass itself).
            raw_resp = self.vlm_model.chat([{"role": "user", "content": vlm_input}], max_new_tokens=min(8192, 256 + 48 * len(imgs)))
            logger.info("Raw VLM response [global window, %d frames]:\\n%s", len(imgs), raw_resp)
            try:
                parsed = parse_vlm_response(raw_resp)
            except ValueError:
                if len(imgs) <= 1: return {"person_0": list(range(len(imgs)))}
                h = len(imgs) // 2
                logger.warning("Global window: unparseable answer on %d frames, retrying as %d + %d", len(imgs), h, len(imgs) - h)
                ga, gb = group(imgs[:h]), group(imgs[h:])
                return {**{f"a{k}": v for k, v in ga.items()}, **{f"b{k}": [i + h for i in v] for k, v in gb.items()}}
            logger.info("Parsed VLM response [global window]:\\n%s", parsed)
            return {k: [int(i) for i in v if 0 <= int(i) < len(imgs)] for k, v in parsed["persons"].items()}

        if len(small) <= MAXKF:
            person_mapping = group(small)
        else:
            parts = []                                             # (representative global kf index, [global kf indices])
            for b0 in range(0, len(small), MAXKF):
                for name, idx in group(small[b0:b0 + MAXKF]).items():
                    if idx: parts.append((b0 + idx[0], [b0 + i for i in idx]))
            logger.info("Global window: %d batch-persons from %d batches; merging", len(parts), (len(small) + MAXKF - 1) // MAXKF)
            merged = group([small[r] for r, _ in parts]) if len(parts) > 1 else {"person_0": [0]}
            used = set(); person_mapping = {}
            for j, (name, idx) in enumerate(merged.items()):
                members = [i for i in idx if i not in used]; used |= set(members)
                if members: person_mapping[f"person_{len(person_mapping)}"] = sorted({k for i in members for k in parts[i][1]})
            for i, (_, kfs) in enumerate(parts):                  # batch-persons the merge pass left out stay their own person
                if i not in used: person_mapping[f"person_{len(person_mapping)}"] = sorted(kfs)
"""
sub('src/agent/base_agent.py', old, new, 'global_window')

# (5) base_agent.py local window: unparseable VLM answer -> abstain on that chunk (12-07, day_6__con_4__P3)
sub('src/agent/base_agent.py',
    """            vlm_response = parse_vlm_response(vlm_response)
            logger.info("VLM response [local window]:\\n%s", vlm_response)
""",
    """            try:
                vlm_response = parse_vlm_response(vlm_response)
            except ValueError:                                     # 12-07: looped / truncated answer -> abstain on this chunk
                logger.warning("LOCAL_PARSE_FAIL chunk %d: %s", chunk_idx, str(vlm_response)[:300])
                vlm_response = {"boxes": []}
            logger.info("VLM response [local window]:\\n%s", vlm_response)
""", 'local_parse_fail')

# (6) io.py: soundfile instead of torchaudio.load (torchaudio 2.10 load needs torchcodec; no aarch64 wheel). Same output.
sub('src/utils/io.py',
    "    waveform, sr = torchaudio.load(audio_file)  # [C, T]\n",
    "    import soundfile as _sf                                   # 12-26 m3: torchaudio.load needs torchcodec (not installable here)\n"
    "    _x, sr = _sf.read(audio_file, dtype=\"float32\", always_2d=True)\n"
    "    waveform = torch.from_numpy(_x.T.copy())  # [C, T]\n",
    'io_soundfile')

# (7) skills/__init__.py: MossFormer2 separator import optional (modelscope needs addict/datasets; unused with agent=no_separation)
sub('src/skills/__init__.py', "from .separator import SpeechSeparationMossformer\n",
    "try:  # 12-26 m3: MossFormer2 separation (modelscope) is unused with agent=no_separation; optional import\n    from .separator import SpeechSeparationMossformer\nexcept Exception:\n    SpeechSeparationMossformer = None\n", 'skills_init')

# (8) tracker.py: channels-first LayerNorm outputs made contiguous on NPU (12-26 m3, transformers 5.8.1 + torch_npu 2.10:
#     GELU on the permuted LayerNorm output fails with "Only c10::MemoryFormat::Contiguous is supported"); same numbers
sub('src/skills/tracker.py',
    "        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False\n",
    "        torch.npu.matmul.allow_hf32 = False; torch.npu.conv.allow_hf32 = False\n"
    "        import transformers.models.sam3_tracker_video.modeling_sam3_tracker_video as _stv   # 12-26 m3: contiguous LayerNorm output\n"
    "        if not getattr(_stv.Sam3TrackerVideoLayerNorm, '_npu_contig', False):\n"
    "            _f = _stv.Sam3TrackerVideoLayerNorm.forward\n"
    "            _stv.Sam3TrackerVideoLayerNorm.forward = lambda self, x: _f(self, x).contiguous()\n"
    "            _stv.Sam3TrackerVideoLayerNorm._npu_contig = True\n",
    'tracker_contig')

# (9) tracker.py: SAM3 tracker eager attention computed in pieces (per object, 1024 query rows) when the attention matrix
#     would exceed 2^28 entries (12-26 m3: long views with many tracked people OOM at 57 GB in the memory cross-attention;
#     eager attention is our NPU workaround, CUDA uses sdpa/flash which never materialises the matrix). Row-wise softmax,
#     so the same numbers; the attention weights of those calls are not returned (the callers discard them).
sub('src/skills/tracker.py',
    "            _stv.Sam3TrackerVideoLayerNorm._npu_contig = True\n",
    "            _stv.Sam3TrackerVideoLayerNorm._npu_contig = True\n"
    "        if not getattr(_stv, '_npu_chunked', False):                 # 12-26 m3: chunked eager attention (memory only)\n"
    "            _stv._orig_eager = _stv.eager_attention_forward\n"
    "            def _chunked(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):\n"
    "                B, H, Q, _ = query.shape; Kn = key.shape[2]\n"
    "                if attention_mask is not None or module.training or B * H * Q * Kn < 2 ** 28:\n"
    "                    return _stv._orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)\n"
    "                outs = []\n"
    "                for b in range(B):\n"
    "                    kt = key[b:b + 1].transpose(2, 3); ob = []\n"
    "                    for q0 in range(0, Q, 1024):\n"
    "                        w = torch.matmul(query[b:b + 1, :, q0:q0 + 1024], kt) * scaling\n"
    "                        w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)\n"
    "                        ob.append(torch.matmul(w, value[b:b + 1]))\n"
    "                    outs.append(torch.cat(ob, 2))\n"
    "                return torch.cat(outs, 0).transpose(1, 2).contiguous(), None\n"
    "            _stv.eager_attention_forward = _chunked; _stv._npu_chunked = True\n",
    'tracker_chunked_attn')

# (10) tracker.py: SAM3 inference state (per-frame memories / outputs of every object) kept on CPU on NPU (12-26 m3: it
#      grows with the view length and OOMs 1700-frame views at 57 GB; verified identical masks/ids vs on-device state)
sub('src/skills/tracker.py',
    "        inference_device=device,\n        processing_device=\"cpu\",\n",
    "        inference_device=device,\n        inference_state_device=(\"cpu\" if str(device).startswith(\"npu\") else None),   # 12-26 m3: state on CPU\n        processing_device=\"cpu\",\n",
    'tracker_state_cpu')
print('ALL_PATCHES_OK')
