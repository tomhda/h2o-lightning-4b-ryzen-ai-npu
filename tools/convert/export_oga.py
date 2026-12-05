"""Export the language model of h2o-lightning-4b to an ONNX Runtime GenAI folder (int4, blocks of 32) with the model
builder that ships in Ryzen AI 1.8.0 (onnxruntime_genai 0.14 `models/`, loaded from the ryzen-ai-1.8.0 environment and
not modified) and the arguments model_generate gives it (`-p int4 -e dml`). model_generate then takes the folder as it
is (it skips its own export when the folder has genai_config.json).

The 1.8.0 environment's transformers (4.57) cannot read qwen3_5, so this runs in the engine environment (transformers
5.19, with environments/convert.txt). The builder reads the transformers 4 names for the rope settings (rope_scaling,
rope_theta, partial_rotary_factor); h2o-lightning-4b's config.json has the transformers 5 name
(text_config.rope_parameters). The only change made here is to put the same values under the old names on the loaded
config before the builder sees it.

  python tools/convert/export_oga.py --model <h2o-lightning-4b folder> --out <folder>
      --builder <ryzen-ai-1.8.0 env>/Lib/site-packages/onnxruntime_genai/models [--config-only]
The output takes the final norm's output as hidden_states (include_hidden_states=true): the engine applies the output
head itself, in float32.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
import time


def _old_rope_names(cfg):
    for c in (cfg, getattr(cfg, "text_config", None)):
        if c is None:
            continue
        rp = getattr(c, "rope_parameters", None)
        if rp and not getattr(c, "rope_scaling", None):
            c.rope_scaling = dict(rp)
        if rp:
            for k in ("rope_theta", "partial_rotary_factor"):
                if k in rp and getattr(c, k, None) is None:
                    setattr(c, k, rp[k])
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the h2oai/h2o-lightning-4b folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--builder", required=True, help="onnxruntime_genai/models of the ryzen-ai-1.8.0 environment")
    ap.add_argument("--config-only", action="store_true", help="build the graph description and genai_config only")
    a = ap.parse_args()
    builder = pathlib.Path(a.builder)
    if not (builder / "builder.py").is_file():
        ap.error(f"no builder.py in {builder}")
    sys.path.insert(0, str(builder))
    import builder as B  # noqa: PLC0415
    from_pretrained = B.AutoConfig.from_pretrained

    class _AutoConfig:
        @staticmethod
        def from_pretrained(*args, **kw):
            return _old_rope_names(from_pretrained(*args, **kw))

    B.AutoConfig = _AutoConfig
    extra = B.parse_extra_options(["include_hidden_states=true"], "dml")
    if a.config_only:
        extra["config_only"] = True
    t = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="h2o-export-") as cache:
        B.create_model("", a.model, a.out, "int4", "dml", cache, **extra)
    print(f"export done in {time.perf_counter() - t:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
