# H2O-Lightning-4B on the AMD Ryzen AI NPU

AMD Ryzen AI NPU (XDNA 2) port of [h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b), H2O.ai's 4B decision model for typed questions (yes/no, choice, score and box) about text and images. It runs the official shim (`h2o_lightning_shim.py` with `serve_config.json`, unmodified) on Windows behind an engine that takes the place of vLLM. The language model and the vision encoder run on the NPU with Ryzen AI Software 1.9.0.

This repository holds the setup, serving and conversion scripts. `setup.ps1` downloads the official model from [h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b) and the NPU parts from [Tomoali/h2o-lightning-4b-ryzen-ai-npu](https://huggingface.co/Tomoali/h2o-lightning-4b-ryzen-ai-npu).

[How it works and what changed](docs/how-it-works.md) · [高速化の仕組みと測定結果](docs/ja/how-it-works.md)

## What runs where

| Stage | Runs on | Precision and shape |
|---|---|---|
| Shim | CPU | The official shim and configuration, started in the order of the official `serve.sh` |
| Vision encoder | NPU and CPU | The first convolution, 24 blocks and merger run as one NPU node with bfp16 weights. Position interpolation and rotary cos/sin run on the CPU. Images are padded to 1,024, 4,096 or 8,192 patches with copies of their own 2×2 patch groups. Above 8,192 patches, the official PyTorch encoder runs on the CPU |
| Language model, prompt reads | NPU and CPU | Asymmetric int4, blocks of 128, k_quant. The NPU runs the projections, MLPs, full attention, Gated DeltaNet convolution and linear attention, and most normalizations. The CPU handles the first normalization, decay calculations, rotary table lookups and masks. Up to 4,096 tokens per read |
| Output head, prompt reads | NPU | int4, blocks of 128, at the last position |
| Embeddings | CPU | The original BF16 table, shared with the constrained box head |
| Box generation | NPU and CPU | The NPU reads the shared prefix once and runs each question and its generated tokens separately. The CPU converts just the rows allowed by the box grammar to float32 and applies them |

This version reads one-way. It saves the state after a shared image prefix, cut at a multiple of 64 tokens. Ordinary questions use a four-entry cache. Box generation keeps its most recent prefix separately and copies the key/value and Gated DeltaNet states for each question. A fused NPU node runs all 32 layers and the final normalization for each generated token.

Two-way reads are available in tag `rai-1.8.0`, with Ryzen AI Software 1.8.0. `READING=two-way` stops this version with that instruction.

## Verified configuration

| | |
|---|---|
| Processor | AMD Ryzen AI 7 PRO 350, 8 cores and 16 logical processors |
| Memory | 32 GB |
| OS | Windows 11 Home, build 26300 |
| NPU driver | 32.0.20102.4480 |
| Ryzen AI Software | 1.9.0 |
| NPU power mode | Default |
| Power source | AC |

## Install

- [Ryzen AI Software 1.9.0 and its NPU driver](https://ryzenai.docs.amd.com/en/latest/inst.html). The installer creates a Python venv, whose default location is `C:\Program Files\RyzenAI\ryzen-ai-1.9.0`.
- Miniforge or another conda installation for the separate engine environment, and Git. An existing engine Python can also be passed explicitly.
- About 16 GB of free SSD space. See [Disk](#disk).

```powershell
git clone https://github.com/tomhda/h2o-lightning-4b-ryzen-ai-npu
cd h2o-lightning-4b-ryzen-ai-npu
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

`setup.ps1` performs three steps.

1. Checks the Ryzen AI 1.9.0 venv and the SDK's `deployment` folder. Setup installs nothing into the SDK venv. The default worker Python is `C:\Program Files\RyzenAI\ryzen-ai-1.9.0\Scripts\python.exe`; the default deployment folder is `C:\Program Files\RyzenAI\1.9.0\deployment`.
2. Creates `h2o-npu-engine` with Python 3.12.16, CPU PyTorch 2.15.0, torchvision 0.29.2 and `environments/engine.txt`, or uses the supplied engine Python.
3. Downloads the official model and parts at the full commits in `configs/example.json`, verifies file sizes and SHA256 hashes, and writes `configs/local.json`. The parts manifest identifies the Ryzen AI version and reading mode.

| Option | Effect |
|---|---|
| `-ModelPath`, `-PartsPath` | Folders for the official model and the parts. An existing folder is checked and completed |
| `-SkipParts` | Downloads the official model and checks the existing parts without downloading them |
| `-SkipDownloads` | Checks the files already in both folders without downloading them |
| `-HfRevision` | Another full commit hash of the parts |
| `-RyzenPython`, `-Deployment` | The SDK venv's `Scripts\python.exe` and the SDK's `deployment` folder in another location |
| `-EngineEnv`, `-EnginePython` | Another conda engine environment name, or an existing engine Python. Setup installs no packages into an existing engine unless `-WithConvert` is set |
| `-WithConvert` | Adds `environments/convert.txt`, including the PyPI `onnxruntime-genai==0.14.1` model builder, to the engine environment |

### Disk

| | Size |
|---|---:|
| Official model (h2oai/h2o-lightning-4b) | 9.38 GB |
| NPU parts (Hugging Face) | 5.42 GB |
| Engine environment | 1.04 GB |

## Start the server

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve.ps1
```

`serve.ps1` checks the official tokenizer files against `engine/*.SHA256`, starts the engine, runs the official `tokenizer_check.py`, starts the shim and sends text and image warm-ups. It prints a line that begins with `H2O-Lightning-4B ready on http://127.0.0.1:8741/v1/systemone` 31 seconds after the first start and 24 seconds after the next. Ctrl-C stops the shim, engine and NPU worker. The worker's log is `logs\worker.log`.

| Variable | Default | Effect |
|---|---|---|
| `READING` | `one-way` | Causal reading; `two-way` requires tag `rai-1.8.0` and Ryzen AI 1.8.0 |
| `PORT` | `8741` | The shim's port |
| `ENGINE_PORT` | `8000` | The engine's loopback port |
| `MAX_IMAGES` | from `serve_config.json` | Images per request, 1 to 16 |
| `BOX_PREFIX_CACHE` | `1` | Reuse the last matching image prefix for box generation. Set to `0` before startup to read each box prompt in full. Ordinary reads keep their own cache either way |
| `AFFINITY` | none | A hexadecimal CPU mask for the engine and worker. `3333` selects the eight logical processors of the four Zen 5 cores on a Ryzen AI 7 PRO 350 |

The shim's `SHIM_*` variables follow the [official model card](https://huggingface.co/h2oai/h2o-lightning-4b#inference-options). This start sets `SHIM_ATTENTION_MODE=causal`.

## Requests

The API is the official one. See [The API](https://huggingface.co/h2oai/h2o-lightning-4b#the-api).

```powershell
Invoke-RestMethod -Method Post -ContentType 'application/json' -InFile .\examples\text.json http://127.0.0.1:8741/v1/systemone | ConvertTo-Json -Depth 8
python examples\request.py examples\screen.json --image screen=C:\path\to\screenshot.png
python examples\request.py examples\box.json --image screen=C:\path\to\screenshot.png
```

[examples/text.json](examples/text.json) asks one yes/no, one choice and one score question about a message.

```json
"answers": {
  "respond": {"type": "noul", "noul": 0.881, "reread": 2},
  "kind": {"type": "choice", "choice": "billing",
           "probabilities": {"billing": 0.939, "incident": 0.035, "chat": 0.026}, "confidence": 0.908},
  "urgency": {"type": "score", "score": 1.427, "legend": {"0": "low", "1": "medium", "2": "high"},
              "probabilities": {"0": 0.078, "1": 0.417, "2": 0.505}, "confidence": 0.258}
}
```

The answers above are rounded. The request took 1.9 seconds.

`examples/request.py` uses only the Python standard library (Python 3.8 or later), encodes image files as data URIs and prints the status, time and response.

### Prompt length

A read takes up to 4,096 tokens. Box generation must also fit its prompt and requested output tokens into that context. The engine reports the official maximum model length of 131,072 to the shim so the shim's state cut and image budget stay as shipped. Longer NPU requests are refused in vLLM's wording, which the shim answers with 422.

### Large images

An image with more than 8,192 processed patches uses the official PyTorch vision encoder on the CPU. The language model still runs on the NPU, within its context limit.

## Measured

### Box generation and memory

On the same Ryzen AI 7 PRO 350, requests with three or four box questions completed faster on all 22 screenshots. The median fell by **19.4%**. The comparison uses the earlier runtime at `86690d7` and the current defaults on Ryzen AI Software 1.9.0, with the same local k_quant model in both runs.

| Metric | Full prompts, float32 table | Shared box prefix, BF16 table |
|---|---:|---:|
| Median time per request | 20.90 s | 16.86 s |
| Visible targets with IoU ≥ 0.5 | 50/54 | 50/54 |
| Mean IoU | 0.843 | 0.845 |
| Presence Brier score, 76 questions | 0.033 | 0.033 |
| Engine private bytes at startup | 4.20–4.21 GB | 2.92 GB |
| Peak combined private bytes during box requests | 13.20 GB | 12.13 GB |

Presence probabilities matched on all 76 questions. Some coordinates and confidence scores changed, particularly for absent targets. With one box per image, a speedup is uncertain. See [performance and accuracy](docs/how-it-works.md#measurements) for the test conditions and the full-prompt option.

### Original 1.9.0 measurements

The following results cover the larger test set before box prefix reuse and BF16 table storage. The earlier 22.0 s box median comes from a separate run.

On the verified machine, one request at a time, through `serve_config.json` as shipped in the default `aa` mode, one-way, without CPU affinity. The reference is the same shim with `src/engine_server.py --engine torch`: official BF16 weights in CPU PyTorch (transformers 5.19.0), with a float32 output head.

The test set has 100 screenshots with 12 questions each: 11 public web pages at 1280×800 and 1920×1080, and 78 office and IT tool screens that are not published. 1,105 of the 1,200 questions have a defined correct answer. Four text cases add 23 questions.

| Correct answers | 1280×800 | 1920×1080 | Office and IT tools | Total |
|---|---:|---:|---:|---:|
| Reference, one-way | 124/126 | 123/126 | 839/853 | 1,086/1,105 |
| NPU 1.9.0, one-way, k_quant | 121/126 | 121/126 | 839/853 | 1,081/1,105 |

The NPU gives the same answer as the reference to 21/23 text questions and 1,180/1,200 screen questions. On the 22 public screens (252 questions with a defined answer), the reference gets 247 correct, the same int4 weights on the CPU get 244, and the NPU gets 242. The NPU vision encoder leaves that total unchanged, though some individual answers change.

| Time per request, median | Text | 1280×800 | 1920×1080 | Office and IT tools |
|---|---:|---:|---:|---:|
| Reference, one-way | 15.9 s | 45.7 s | 158.9 s | 56.4 s |
| NPU 1.9.0, one-way, k_quant | 4.6 s | 7.9 s | 15.5 s | 9.8 s |

- A screenshot request has 12 questions; time runs from sending the request to the response. Some answers below 0.80 confidence trigger a larger-image read.
- At 1280×800, the vision encoder takes about 0.7 s, the shared prefix 1.4–1.5 s and each question about 0.47 s. Continuations of 2–115 tokens take 0.36–0.40 s inside the worker; NPU execution shapes advance in 128-token steps for these reads.
- These measurements use the Default NPU power mode. With `xrt-smi configure --pmode turbo`, three 1280×800 requests take 7.7–8.0 s, against 8.0–8.3 s in Default.

Box questions: 76 questions on the 22 public screenshots, 54 about a visible element and 22 about an absent element. Both engines start one-way, with no CPU affinity.

| | IoU ≥ 0.5 | Mean IoU | Presence Brier score | Time per request, median |
|---|---:|---:|---:|---:|
| Reference, one-way | 50/54 | 0.859 | 0.020 | 132.1 s |
| NPU 1.9.0, one-way, k_quant | 50/54 | 0.843 | 0.033 | 22.0 s |

All 76 NPU boxes are readable. A request has three or four box questions. IoU is against hand-marked boxes, with 0 for an unread box. The numbers of a box answer change slightly from run to run: the same box request sent twice gave the same boxes, with confidence and presence values up to 0.04 apart. Screen and text answers repeat exactly.

| Memory, private bytes | |
|---|---:|
| NPU worker after the start | 7.4 GB |
| Engine after the start | 4.3 GB |
| NPU worker, highest | 8.6 GB |
| Engine, highest | 4.9 GB |
| Engine, NPU worker and shim together, highest | 13.4 GB |

- Sampled once a second while the 126 requests of the test set ran one after another.

From a fresh copy of this repository with a new engine environment and rebuilt parts, the four text cases and the 11 screenshots at 1280×800 gave the same probabilities as the runs above. The 11 box requests at 1280×800 gave the same found and not-found answers, and boxes with an IoU of 0.93 or more with those of the runs above.

### Tag rai-1.8.0 (Ryzen AI Software 1.8.0)

The following results belong to the earlier release, on the same processor and memory with NPU driver 32.0.20102.3930, Default power mode and AC. That release supports two-way and one-way reads, uses int4 blocks of 32 and runs box token continuations on the CPU int4 model.

| Correct answers | 1280×800 | 1920×1080 | Office and IT tools | Total |
|---|---:|---:|---:|---:|
| Reference, two-way | 122/126 | 123/126 | 836/853 | 1,081/1,105 |
| NPU, two-way | 122/126 | 124/126 | 834/853 | 1,080/1,105 |
| Reference, one-way | 124/126 | 123/126 | 839/853 | 1,086/1,105 |
| NPU, one-way | 120/126 | 122/126 | 833/853 | 1,075/1,105 |

- Two-way, the NPU gave the same answer as the reference to 23 of 23 text questions and 1,179 of 1,200 screen questions. One-way, 23 of 23 and 1,172 of 1,200.

| Time per request, median | Text | 1280×800 | 1920×1080 | Office and IT tools |
|---|---:|---:|---:|---:|
| Reference, two-way | 14.0 s | 201.6 s | 327.8 s | 200.6 s |
| NPU, two-way | 13.0 s | 60.8 s | 100.7 s | 74.7 s |
| Reference, one-way | 15.9 s | 45.7 s | 158.9 s | 56.4 s |
| NPU, one-way | 14.4 s | 21 s | 38 s | 24 s |

- A screenshot request has 12 questions. Times run from sending the request to the response.
- Two-way, a 1280×800 request spent 55.6 of its 60.8 seconds in the 12 language model reads, about 4.6 seconds per read. The vision encoder took 0.7 to 3.7 seconds per image.
- Some answers below 0.80 confidence are read again with a larger image, which adds reads to a request.

Box questions: 76 questions on the 22 public screenshots, 54 of them about an element on the screen and 22 about an element that is not there. The engine and the NPU worker were limited to the eight logical processors of the Zen 5 cores (`AFFINITY=3333`).

| | IoU ≥ 0.5 | Mean IoU | Presence Brier score, two-way / one-way | Time per request, median |
|---|---:|---:|---:|---:|
| Reference | 50/54 | 0.859 | 0.008 / 0.020 | 147.3 s |
| NPU | 49/54 | 0.831 | 0.027 / 0.050 | 52.2 s |

- A box request has three or four box questions. IoU is against boxes marked by hand on the screenshots, with 0 for an unread box.
- The box tokens are the same in two-way and one-way starts, because the shim asks for box generation without the two-way flag.

## Differences from the official serving

- **Engine.** `src/engine_server.py` answers the vLLM routes used by the shim, one request at a time under a lock. It uses the official tokenizer and chat template; the official tokenizer check runs at each start.
- **Reading.** One-way only. The official default is two-way, with residual calibration. Tag `rai-1.8.0` supports that mode on Ryzen AI 1.8.0.
- **Precision.** Asymmetric int4 k_quant, blocks of 128, including the prompt head. Export uses the PyPI ONNX Runtime GenAI 0.14.1 builder, with float32 normalization and decay constants restored before export. The official weights are BF16.
- **Prompt length.** 4,096 tokens per NPU read, against the official 131,072.
- **Generation.** Only the two official box schemas. The constraint matches xgrammar 0.2.9's permitted token sets in all 4,026 and 4,025 states. Other generation is refused; the shim answers with 422. This model release has no adaptive reasoning.
- **Vision encoder.** Converted from [amd/Qwen3.5_4B_rai_1.9.0_npu](https://huggingface.co/amd/Qwen3.5_4B_rai_1.9.0_npu). Its 297 weight tensors are bit-identical to h2o-lightning-4b's. Copy padding reduces the effect of unmasked padding; rotary frequencies use the reference float32 values. Position interpolation and rotary cos/sin run on the CPU.

## Rebuilding the parts

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -WithConvert -SkipDownloads
powershell -NoProfile -ExecutionPolicy Bypass -File .\convert.ps1
```

`convert.ps1` downloads the pinned AMD vision export and checks its SHA256, exports the language model with `--int4-head --extra include_hidden_states=true int4_block_size=128 int4_algo_config=k_quant`, and runs Ryzen AI 1.9.0 `model_generate --npu --token_fusion`. Its temporary output path contains `qwen3_5`, which selects the matching NPU kernels. The final folders are `language-npu` and `vision-npu`.

`tools/convert/rai_patch190/` applies four process-local fixes: absorb the CPU conv/normalization casts, retain hidden-state outputs read outside the fused region, prune only the prompt head, and disable BiasGelu fusion in vision preprocessing. Installed SDK files are unchanged. The 1.9.0 SDK's 0.18 builder produces a different graph; export uses the separately pinned PyPI 0.14.1 builder. `-Builder` accepts another tested 0.14 `models` folder. Builder source from AMD's SDK is not bundled here.

The script creates the first NPU session of the language model and of the vision encoder with relative model and cache paths. The NPU runtime then writes the `dd_metastate_*` files that later sessions read, without the path of the machine, and the cache constants they replace (2.8 GB in 1,331 files for the language model) are removed. `tools/check_paths.py` scans every file, including binary state files and ZIP members, for absolute paths. The script keeps the graph, configuration, referenced weights and runtime cache inputs, then writes a SHA256 manifest. It removes export copies of the tokenizer, compiler reports and intermediate models.

The export runs ONNX Runtime's k_quant in chunks of 16,384 groups of 128 weights. Each group is quantized on its own, so the result is bit-identical to the unchunked function, which holds more than ten arrays of 2.4 GiB at once for the output head (248,320 × 2,560) and ran out of memory on the verified machine.

On the verified configuration the script took 27 minutes: 18.5 for the export, 3 for the language model's NPU conversion, 1 for the vision encoder and 3.4 for the path check. The output folder and its temporary files took up to 19.5 GB of disk while the script ran.

Two runs of the script gave 42 files of the same sizes, 29 of them with the same SHA256, among them every weight file and both compiled constant files. `language-npu/model.onnx` held the same nodes, initializers and value information in another order. The 11 `dd_metastate_*.state` and `.meta` files and the vision cache's description differ because the NPU runtime writes them differently in every first session. `language-npu/model.bin` and `model.onnx.data` have the same SHA256 as the model that gave the measurements above.

The default destination is `rebuild\`; `-Out` selects a new folder. `-EnginePython`, `-RyzenPython`, `-Deployment` and `-ModelPath` allow rebuilding before setup writes `configs/local.json`. To serve rebuilt parts, run setup with `-PartsPath <folder> -SkipDownloads`.

## Repository layout

| Path | Contents |
|---|---|
| `setup.ps1`, `serve.ps1`, `convert.ps1` | PowerShell entry points |
| `src/` | Engine server, NPU and CPU reference engines, NPU worker, box constraint and vision padding |
| `docs/` | How the engine reuses box prefixes, memory use and paired results in English and Japanese |
| `tools/convert/` | Language export, 1.9.0 conversion, cache creation, vision fixes and runtime file selection |
| `tools/download.py`, `tools/make_manifest.py`, `tools/check_paths.py` | Pinned downloads and hashes, manifests and machine-path checks |
| `configs/example.json` | Runtime version and pinned revisions |
| `environments/` | Pinned engine and conversion packages |
| `examples/` | Request files and a client |
| `tests/` | CPU tests of the worker's state handling, the engine and the chunked quantization |
| `LICENSE`, `LICENSE-Apache-2.0.txt`, `NOTICE` | Script license, model license and sources |

## License

The scripts use the MIT License ([LICENSE](LICENSE)). The NPU parts derive from h2oai/h2o-lightning-4b under the Apache License 2.0, Copyright 2026 H2O.ai, Inc., fine-tuned from Qwen/Qwen3.5-4B, Copyright 2026 Alibaba Cloud. The vision encoder also derives from AMD's Qwen3.5 export; AMD's modifications are under the MIT License, Copyright (c) 2025 Advanced Micro Devices, Inc. The Apache text is in [LICENSE-Apache-2.0.txt](LICENSE-Apache-2.0.txt). The official shim and model files are downloaded from H2O.ai.

This port is unofficial. See [NOTICE](NOTICE) for sources and licenses. AMD and Ryzen are trademarks of Advanced Micro Devices, Inc.
