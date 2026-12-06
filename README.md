# H2O-Lightning-4B on the AMD Ryzen AI NPU

AMD Ryzen AI NPU (XDNA 2) port of [h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b), H2O.ai's 4B decision model for typed questions (yes/no, choice, score and box) about text and images. It runs the official shim (`h2o_lightning_shim.py` with `serve_config.json`, unmodified) on Windows behind an engine that takes the place of vLLM. The language model's prompt reads and the vision encoder run on the NPU.

This repository holds the setup, serving and conversion scripts. `setup.ps1` downloads the official model from [h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b) and the NPU parts from [Tomoali/h2o-lightning-4b-ryzen-ai-npu](https://huggingface.co/Tomoali/h2o-lightning-4b-ryzen-ai-npu).

## What runs where

| Stage | Runs on | Precision and shape |
|---|---|---|
| Shim | CPU | The official `h2o_lightning_shim.py` and `serve_config.json`, started as the official `serve.sh` starts them |
| Vision encoder | NPU and CPU | The 24 blocks run on the NPU as one node with bfp16 weights. The CPU computes the position embeddings and the rotary cos/sin. Images are padded to 1,024, 4,096 or 8,192 patches. Images above 8,192 patches use the official weights in PyTorch on the CPU |
| Language model, prompt reads | NPU and CPU | int4 weights in blocks of 32. The NPU runs the 200 MLP and projection matrix multiplications, the activations and the element-wise products. The CPU runs the normalizations, the Gated DeltaNet linear attention and convolution, the eight full-attention layers and the projections narrower than 64 outputs. Up to 4,096 tokens per read |
| Embeddings and output head | CPU | The official BF16 weights. The output head is computed in float32 |
| Box generation | NPU and CPU | The prompt is read on the NPU. Each following token is read by the same int4 model on the CPU, constrained to the box schemas |

Two-way reads, the official default, lift the causal mask in the eight full-attention layers and return the residual stream entering layers 10, 16, 21 and 26 for the official calibration head. A two-way read reads the whole prompt every time. A one-way read keeps the model state after the part of the prompt that ends before the image's last tokens, at a multiple of 64 tokens, and the next question about the same image reads only the rest.

## Verified configuration

| | |
|---|---|
| Processor | AMD Ryzen AI 7 PRO 350, 8 cores and 16 logical processors |
| Memory | 32 GB |
| OS | Windows 11 Home, build 26300 |
| NPU driver | 32.0.20102.3930 |
| Ryzen AI Software | 1.8.0 |
| NPU power mode | Default |
| Power source | AC |

## Install

- [Ryzen AI Software 1.8.0](https://ryzenai.docs.amd.com/en/1.8/inst.html) with its NPU driver. The installer creates the `ryzen-ai-1.8.0` conda environment.
- Miniforge or another conda installation, and Git.
- About 18 GB of free SSD space. See [Disk](#disk).

```powershell
git clone https://github.com/tomhda/h2o-lightning-4b-ryzen-ai-npu
cd h2o-lightning-4b-ryzen-ai-npu
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

`setup.ps1` performs three steps.

1. Finds the `ryzen-ai-1.8.0` environment and the SDK's `deployment` folder. The NPU worker runs in that environment as installed. Setup installs nothing into it.
2. Creates `h2o-npu-engine` with Python 3.12.16, PyTorch 2.15.0 and torchvision 0.29.2 for the CPU, and `environments/engine.txt`.
3. Downloads h2oai/h2o-lightning-4b into `models\h2o-lightning-4b` at the commit set in `configs/example.json` and checks each file's size, and the SHA256 of each LFS file, against that commit. Downloads the files listed in the parts' `manifest.json` into `parts\` at the commit set in `configs/example.json` and checks their sizes and SHA256 hashes. Writes `configs/local.json`.

| Option | Effect |
|---|---|
| `-ModelPath`, `-PartsPath` | Folders for the official model and the parts. An existing folder is checked and completed |
| `-SkipParts` | Downloads the official model and checks the parts already in `-PartsPath` without downloading them |
| `-SkipDownloads` | Checks the files already in both folders without downloading |
| `-HfRevision` | Another full commit hash of the parts |
| `-RyzenEnv`, `-RyzenPath` | Another name for the Ryzen AI environment, or another SDK folder (default `C:\Program Files\RyzenAI\1.8.0`) |
| `-EngineEnv` | Another name for the engine environment |
| `-WithConvert` | Adds the packages that `convert.ps1` needs (`environments/convert.txt`) |

### Disk

| | Size |
|---|---:|
| Official model (h2oai/h2o-lightning-4b) | 9.38 GB |
| NPU parts (Hugging Face) | 7.52 GB |
| Engine environment | 1.04 GB |

## Start the server

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve.ps1
```

`serve.ps1` follows the order of the official `serve.sh`. It checks the official tokenizer and calibration head files against the model's `engine/*.SHA256`, starts the engine, runs the official `tokenizer_check.py` against it, starts the shim and sends one text and one image request through it. It prints a line that begins with `H2O-Lightning-4B ready on http://127.0.0.1:8741/v1/systemone` about 45 seconds after the start. Ctrl-C stops the shim, the engine and the NPU worker. The NPU worker's log is `logs\worker.log`.

Environment variables, as for `serve.sh`:

| Variable | Default | Effect |
|---|---|---|
| `READING` | `two-way` | `one-way` reads every prompt one-way (`SHIM_ATTENTION_MODE=causal`) without the residual stream |
| `PORT` | `8741` | The shim's port |
| `ENGINE_PORT` | `8000` | The engine's port, on 127.0.0.1 |
| `MAX_IMAGES` | from `serve_config.json` | Images per request, 1 to 16 |
| `AFFINITY` | none | A hexadecimal CPU mask for the engine and the NPU worker. `3333` selects the eight logical processors of the four Zen 5 cores of a Ryzen AI 7 PRO 350 |

The shim's own `SHIM_*` variables work as described in the [official model card](https://huggingface.co/h2oai/h2o-lightning-4b#inference-options).

## Requests

The API is the official one. See [The API](https://huggingface.co/h2oai/h2o-lightning-4b#the-api) in the official model card.

```powershell
Invoke-RestMethod -Method Post -ContentType 'application/json' -InFile .\examples\text.json http://127.0.0.1:8741/v1/systemone | ConvertTo-Json -Depth 8
```

[examples/text.json](examples/text.json) asks one yes/no, one choice and one score question about a message.

```json
"answers": {
  "respond": {"type": "noul", "noul": 0.938},
  "kind": {"type": "choice", "choice": "billing",
           "probabilities": {"billing": 0.996, "incident": 0.002, "chat": 0.002}, "confidence": 0.994},
  "urgency": {"type": "score", "score": 1.428, "legend": {"0": "low", "1": "medium", "2": "high"},
              "probabilities": {"0": 0.084, "1": 0.403, "2": 0.513}, "confidence": 0.269}
}
```

The answers above are rounded. The request took 4.2 seconds.

`examples/request.py` uses only the Python standard library and runs with any Python 3.8 or later, such as the engine environment's. It puts image files into the request as data URIs and prints the status, the time and the response.

```powershell
python examples\request.py examples\screen.json --image screen=C:\path\to\screenshot.png
python examples\request.py examples\box.json --image screen=C:\path\to\screenshot.png
```

### Prompt length

A read takes up to 4,096 tokens, the length set for the NPU session. The engine reports the official maximum model length of 131,072 tokens to the shim, so the shim's state cut and image budget stay as shipped. A prompt over 4,096 tokens is refused in vLLM's wording within 0.1 seconds, which the shim answers with 422. A 1280×800 screenshot with one question takes about 1,030 tokens. A two-way read of 4,055 tokens took 26.8 seconds.

### Large images

With the shipped image budget, the image re-read of a screenshot over about 2.1 million pixels, such as 2560×1440, has more than 8,192 patches, and the vision encoder runs on the CPU. A 2560×1600 screenshot read at 12,800 patches (`SHIM_MAX_PIXELS=3276800`) took 151.5 seconds for two questions.

## Measured

On the verified machine, one request at a time, through `serve_config.json` as shipped in the default `aa` mode. The reference is the same shim with `src/engine_server.py --engine torch`: the official BF16 weights in PyTorch on the CPU (transformers 5.19.0) with the output head in float32.

The test set has 100 screenshots with 12 questions each: 11 public web pages (search, sign-in, error, documentation, article and dashboard pages) at 1280×800 and at 1920×1080, and 78 office and IT tool screens that are not published. 1,105 of the 1,200 questions have a defined correct answer. Four text cases add 23 questions.

| Correct answers | 1280×800 | 1920×1080 | Office and IT tools | Total |
|---|---:|---:|---:|---:|
| Reference, two-way | 122/126 | 123/126 | 836/853 | 1,081/1,105 |
| NPU, two-way | 122/126 | 124/126 | 834/853 | 1,080/1,105 |
| Reference, one-way | 124/126 | 123/126 | 839/853 | 1,086/1,105 |
| NPU, one-way | 120/126 | 122/126 | 833/853 | 1,075/1,105 |

- Two-way, the NPU gave the same answer as the reference to 23 of 23 text questions and 1,179 of 1,200 screen questions. One-way, 23 of 23 and 1,172 of 1,200.
- With the vision encoder on the CPU, 23 of the 26 one-way answers that differ from the reference differ in the same way when the int4 language model runs on the CPU. These differences come from the int4 weights.
- The vision encoder output had a cosine similarity of 0.93 to 0.98 with the PyTorch BF16 output on seven image sizes from 4,000 to 8,160 patches.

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

| Memory, private bytes | |
|---|---:|
| NPU worker after loading | 8.3 GB |
| Engine after loading | 3.1 GB |
| NPU worker during a two-way read of 4,055 tokens | 12.7 GB |
| Engine while encoding a 12,800-patch image on the CPU | 3.7 GB |
| Engine, NPU worker and shim together, highest | 15.8 GB |

- Sampled once a second. The NPU worker returned to 8.5 GB within 20 seconds after the 4,055-token read.

From a fresh clone with a new engine environment and a new download of the official model, the four text cases and the 11 screenshots at 1280×800 gave the same probabilities as the runs above, two-way and one-way, and the 11 box requests at 1280×800 gave the same boxes.

## Differences from the official serving

- **Engine.** `src/engine_server.py` answers the calls the shim makes to vLLM (`/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/v1/chat/completions` and `/v1/completions`), one at a time. It uses the official tokenizer and chat template, and the official `tokenizer_check.py` checks it at every start.
- **Precision.** The language model uses int4 weights in blocks of 32, exported with the ONNX Runtime GenAI model builder of Ryzen AI Software 1.8.0. The official serving uses the BF16 weights.
- **Prompt length.** 4,096 tokens per read. The official serving reads up to 131,072.
- **Generation.** The engine generates only for the two box schemas of the official `box.py`. Its constraint gives the same permitted token sets as xgrammar 0.2.9 in all 4,026 and 4,025 states of the two schemas. Other generation is refused, which the shim answers with 422. This release of the model has no adaptive reasoning, so no mode asks for free text.
- **Vision encoder.** The NPU encoder is converted from the ONNX export of the Qwen3.5-4B vision encoder in [amd/Qwen3.5_4B_rai_1.9.0_npu](https://huggingface.co/amd/Qwen3.5_4B_rai_1.9.0_npu). Its 297 weight tensors are bit-identical to those of h2o-lightning-4b. The conversion restores the fractional part in the position embedding interpolation, which Ryzen AI 1.8.0's graph optimization reduces to zero. The padding to the NPU's patch counts repeats evenly spaced 2×2 groups of the image's own patches instead of adding zero patches.

## Rebuilding the parts

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -WithConvert -SkipDownloads
powershell -NoProfile -ExecutionPolicy Bypass -File .\convert.ps1
```

`convert.ps1` downloads `vision.onnx` from amd/Qwen3.5_4B_rai_1.9.0_npu at a pinned commit and checks its SHA256. It then exports the int4 language model with the model builder in the `ryzen-ai-1.8.0` environment, converts it for the NPU with `model_generate`, adds the two-way input and the residual outputs to both language models, and converts the vision encoder with `onnx_utils`. It creates the vision encoder's NPU session once, which writes the `dd_metastate_*` files that later sessions read, and removes the files the server does not read. `tools/convert/rai_patch/` adds the shape inference that Ryzen AI 1.8.0 lacks for the Gated DeltaNet operators and keeps the operators whose NPU results were wrong on the CPU. It changes nothing in the installed SDK. Finally the script writes `manifest.json` and compares it with the parts in `configs/local.json`.

On the verified configuration the script took 13 minutes, 10 of them in `model_generate`. Compared with the parts on Hugging Face, 19 of the 25 files had the same SHA256. `language-npu/model.onnx` and `vision-npu/replaced.onnx` held the same graph with its `value_info` in another order. The four `dd_metastate_*.state` and `.meta` files had the same sizes; the NPU runtime writes them differently even in two first sessions on the same model. The rebuilt vision encoder gave bit-identical outputs at 1,024, 3,840 and 8,192 patches, and the rebuilt parts gave the same probabilities as the released parts on the four text cases and the 11 screenshots at 1280×800, two-way.

The default destination is `rebuild\`. Use `-Out` to choose another folder. To serve rebuilt parts, set `parts_path` in `configs/local.json` to that folder.

## Repository layout

| Path | Contents |
|---|---|
| `setup.ps1`, `serve.ps1`, `convert.ps1` | PowerShell entry points |
| `src/` | The engine server, the NPU and PyTorch engines, the NPU worker, the box constraint and the vision padding |
| `tools/convert/` | Language model export, NPU conversion, two-way outputs, vision encoder conversion and the Ryzen AI 1.8.0 conversion patches |
| `tools/download.py`, `tools/make_manifest.py` | Pinned downloads with size and SHA256 checks, and SHA256 manifests |
| `configs/example.json` | Pinned revisions |
| `environments/` | Pinned packages of the engine environment |
| `examples/` | Request files and a client |
| `LICENSE`, `LICENSE-Apache-2.0.txt`, `NOTICE` | The scripts' license, the license of the official model and the parts, and sources |

## License

The scripts use the MIT License ([LICENSE](LICENSE)). The NPU parts are derived from h2oai/h2o-lightning-4b under the Apache License 2.0, Copyright 2026 H2O.ai, Inc., which is fine-tuned from Qwen/Qwen3.5-4B, Copyright 2026 Alibaba Cloud. The vision encoder is also derived from amd/Qwen3.5_4B_rai_1.9.0_npu, whose modifications are under the MIT License, Copyright (c) 2025 Advanced Micro Devices, Inc. The text of the Apache License 2.0 is in [LICENSE-Apache-2.0.txt](LICENSE-Apache-2.0.txt). The official shim and model files are downloaded from H2O.ai and are not part of this repository.

This port is unofficial. See [NOTICE](NOTICE) for sources and licenses. AMD and Ryzen are trademarks of Advanced Micro Devices, Inc.
