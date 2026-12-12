# How H2O-Lightning-4B runs on the Ryzen AI NPU

[Setup and examples](../README.md) · [日本語](ja/how-it-works.md)

For several box questions about one screenshot, put them in the same request. For example, ask for the search field and the search button as two targets. The engine reads the shared part of the image prompt once. Each target still gets its own coordinates, confidence and presence estimate.

## Where the work runs

| Stage | CPU | NPU |
|---|---|---|
| Input | The official shim builds prompts. The engine tokenizes them, preprocesses images and looks up BF16 embeddings. | The vision encoder processes up to 8,192 patches per image. Larger images use the CPU encoder. |
| Prompt | Prepare positions, masks and decay terms. | Run projections, MLPs, full attention, Gated DeltaNet and the last-position int4 head for ordinary reads. |
| Box generation | Enforce the JSON grammar and score the allowed tokens in float32. | Read the prompt, then run all 32 layers and the final normalization in one fused node per generated token. |

## Reusing a box prompt

The vision cache already avoids running the encoder again for each question. The language model still has to process the image features in the context of the system prompt. The shim uses different system prompts for generating coordinates and for deciding whether a target is present.

The [engine](../src/npu_engine.py) keeps the most recent coordinate-generation prefix separately from the four prefixes used by ordinary reads, including presence checks. The [cache key](../src/torch_engine.py) includes the prefix token IDs, the image digests in order and the processed image grids. Changing the target text after the cut allows reuse. Changing the system tokens, image or grid invalidates the match.

The cut rounds the end of the last image down to a multiple of 64 tokens, the Gated DeltaNet chunk size. It can fall inside the image. The engine builds embeddings and rotary positions for the entire prompt before slicing it. Prompts without a suitable image prefix or with fewer than two remaining tokens take the full path. A one-token suffix would select the decode graph.

For example, three questions on one 1280×800 screen took 1,115, 1,119 and 1,116 prompt tokens. With caching, the model reads 1,024 tokens once and continues with 91, 95 and 92 tokens. The API still reports the original input lengths.

The [worker](../src/lm_worker.py) copies the key/value buffers, convolution state and recurrent state into a private branch for each question. It updates that branch in place during decoding and drops it when generation ends, including on an exception. Concatenating the targets would carry recurrent state from one question into the next.

## Memory and precision

The official embedding and output weights share a table of 248,320 × 2,560 BF16 values. Keeping the table in BF16 saves 1,271,398,400 bytes compared with a full float32 copy. The [box head](../src/box_grammar.py) selects rows allowed by the current grammar state before converting them to float32. The dot product and log-softmax still run in float32. Ordinary reads continue to use the NPU's int4 output head.

## Measurements

We compared `86690d7` with both changes enabled on a Ryzen AI 7 PRO 350 with 32 GB, Windows 11, driver 32.0.20102.4480 and Ryzen AI Software 1.9.0. Both used the same local k_quant conversion, AC power, Default NPU power mode, eight threads each for the engine and worker, and the official shim in one-way `aa` mode. We timed one HTTP request per screenshot per configuration, including the presence checks. In the first group of 11 screens, the earlier runtime ran first. In the other 11, the order was reversed. Each group included both resolutions.

| Metric | Earlier runtime | With both changes |
|---|---:|---:|
| Median for three boxes, 12 screens | 19.42 s | 15.48 s |
| Median for four boxes, 10 screens | 25.48 s | 18.87 s |
| Median across all 22 screens | 20.90 s | 16.86 s |
| Median prompt time for the second and later targets, 54 questions | 2.45 s | 0.51 s |
| Engine private bytes at startup | 4.20–4.21 GB | 2.92 GB |
| Peak combined private bytes during box requests | 13.20 GB | 12.13 GB |

All 22 requests were faster. The reduction in the median was 19.4% using unrounded times. One screen reused a presence result from warm-up in both configurations. Excluding it gave a 19.3% reduction. The prompt times exclude token generation and presence checks. The memory peak is the largest simultaneous sum for the engine, worker and shim, sampled every 250 ms. The worker holds an extra prefix, so the overall saving is smaller than the table size difference.

### What changed in the answers

- All 76 boxes parsed. The same 50 of 54 visible targets reached an intersection over union (IoU) of at least 0.5 with the hand-marked box. Mean IoU changed from 0.843 to 0.845. Coordinates matched exactly for 37 visible targets. The largest absolute confidence change on visible targets was 0.018.
- Presence probabilities matched for all 76 targets. For the 22 absent targets, returned coordinates could differ substantially and confidence changed by up to 0.316. A valid box does not establish that the target is visible. Check `present` separately.
- All 23 text answers and 24 ordinary screenshot answers matched, including probabilities. With fixed hidden states, the BF16 and float32 tables gave bit-identical constrained log probabilities for all 25 steps of a saved box generation.

## When to use the full prompt

The first box on a new image pays for the split and state copy. In two single-box checks on the same image, each configuration was faster once. To use the earlier full-prompt path, set `$env:BOX_PREFIX_CACHE = '0'` before starting `serve.ps1`, or pass `--no-box-prefix-cache` directly to `src/engine_server.py`. Both paths keep the BF16 table. The model files and API are unchanged.
