<h1 align="center">DeepSeek-V4.1-Flash-1017 on two DGX Sparks</h1>

<p align="center">A sparkrun recipe for DeepSeek-V4.1-Flash-1017 (EXL3 2.9 bpw, Engram from local NVMe) at TP=2 over CX-7.<br>TensorFold-based engine, exact DSpark drafts with a refit drafter, OpenAI-compatible endpoint.</p>

<table align="center">
  <tr>
    <td align="center"><h2>160.5 / 136.3</h2><b>thinking-75 / prose C8</b><br><sub>tok/s (+0.8% / +1.5% vs v1.4.0; code C4/C8 142.3 / 181.7, base C4/C8 143.8 / 182.4 tok/s)</sub></td>
    <td align="center"><h2>98.7%</h2><b>speculative DSpark reuse</b><br><sub>7,241 / 7,340 hits across C1–C8 (99.0% on default top_p=0.95 via SPEC_NUCLEUS)</sub></td>
    <td align="center"><h2>1,122 / 2,598</h2><b>cold prefill at 1K / 128K</b><br><sub>tok/s (+5.8% / +5.9% vs v1.4.0; 512 848.9 +20.5%, 2K 1,410, 32K 2,582 tok/s)</sub></td>
    <td align="center"><h2>113 s</h2><b>cold boot & exactness</b><br><sub>dropcache boot, 0-spill sm_121 kernels, 32/32 bit-exact vs v1.4.0 & C8==C1</sub></td>
  </tr>
</table>

<p align="center"><sub>262K context, 8 sequences in parallel, FP8 KV, DSpark drafts with drafter D1, v1.5.0 against v1.4.0 on my pair, 2026-12-01</sub></p>

<details>
<summary><sub>Measurement details</sub></summary>

| Metric | v1.4.0 | v1.5.0 | Workload | Sampling | Statistic |
|---|--:|--:|---|---|---|
| Decode C1 / C4 / C8, code | 97.06 / 141.30 / 181.69 tok/s | 97.25 / 142.32 / 181.69 tok/s (+0.2% / +0.7% / parity; C1 TTFT -57%) | 8 short code prompts, 512 tokens | `serve` (`T=1.0, top_p 1.0`) | median of 2 repeats |
| Decode C1 / C4 / C8, code (`base`) | 96.78 / 141.68 / 180.34 tok/s | 96.48 / 143.82 / 182.35 tok/s (-0.3% / +1.5% / +1.1%) | 8 short code prompts, 512 tokens | `base` (`T=1.0, top_p 0.95`) | median of 2 repeats |
| Decode C1 / C4 / C8, prose | 52.37 / 103.48 / 134.26 tok/s | 52.70 / 103.11 / 136.32 tok/s (+0.6% / -0.4% / +1.5%) | 8 short prompts, 512 tokens | `serve` (`T=1.0, top_p 1.0`) | median of 2 repeats |
| Decode C1 / C4 / C8, thinking-75 | 79.33 / 126.00 / 159.21 tok/s | 80.21 / 127.74 / 160.51 tok/s (+1.1% / +1.4% / +0.8%) | 8 short prompts, 512 tokens (reasoning included) | `serve` (`T=1.0, top_p 1.0`) | median of 2 repeats |
| Cold prefill, 512 / 1K / 2K / 4K | 704.3 / 1,060.0 / 1,392.4 / 1,826.3 tok/s | 848.9 / 1,121.7 / 1,409.9 / 1,676.6 tok/s (+20.5% / +5.8% / +1.3% / -8.2%) | real text, C1, fresh nonces (1 token out) | greedy | median of 3 runs |
| Cold prefill, 16K / 32K / 128K | 2,423.4 / 2,555.1 / 2,452.3 tok/s | 2,392.5 / 2,582.3 / 2,597.7 tok/s (-1.3% / +1.1% / +5.9%, -3.00 s at 128K) | real text, C1, fresh nonces (1 token out) | greedy | median of 3 runs |
| Speculative DSpark reuse | 6,274 / 6,354 (98.74%) | 7,241 / 7,340 (98.65%; 98.48% `serve`, 98.96% `base`) | cumulative C1–C8 suites (`/health` `spec_draft`) | `serve` + `base` | cumulative hits / drafts |
| Boot & exactness | 115 s cold boot | 113 s dropcache boot (88 s post-launch); 32/32 match 1.000 vs v1.4.0 & C8==C1 | 23/23 prebuilt CUDA extensions; `MemAvailable` 7.68 / 9.11 GiB | `serve` / greedy | one boot |

Measured on the two DGX Sparks with drafter D1 on 2026-12-01 (`ghcr.io/ursuciprian/ds41-tensorfold:v1.5.0`, engine commit `b377dbb`), with the recipe settings (`TF_DSV41_PF_INDEX_SPLIT: '256'`, `TF_DSV41_SNAP_ASYNC: '1'`, `TF_DSV41_SPEC_NUCLEUS: '1'`, `TF_DSV41_DENSE_V3_SK3: 'opt'`). On `4K` and `16K` prefill, repeat 3 reached `1,899.2` and `2,496.8 tok/s`. `v1.5.1` (`fc77907`, 2026-12-08) is a bug-fix patch over `v1.5.0` with identical CUDA kernels and `32/32` bit-exact tokens ([BENCHMARKS.md](BENCHMARKS.md#2026-12-08-v151-release-recipe)).

Method, prompts and the full tables: [BENCHMARKS.md](BENCHMARKS.md#2026-12-01-v150-release-recipe). Chart data:
[docs/data/bench.csv](docs/data/bench.csv).

</details>

This is a work in progress. I am working on speed (drafter D2 distillation on code, prose, and reasoning; trunk attention / shared-expert requantization), and the numbers above are what the recipe in this repo does today. Nothing here counts a speedup I have not
measured end to end.

## Quick start

Requirements:

- 2x DGX Spark with the ConnectX-7 ports cabled back to back, both RoCE rails up.
- [sparkrun](https://sparkrun.dev) 0.3.8 or newer, with both nodes reachable over SSH.
- About 315 GiB free on each node's NVMe, and about 285 GiB more on the node that packs the Engram tables
  while it packs (see [Hardware and storage](#hardware-and-storage)).
- The checkpoint, the drafter overlay and the packed Engram shards in place under `/srv/ds41` on both nodes:
  [docs/setup.md](docs/setup.md) walks through the download, the packing, the copy to the worker and the drafter.

```sh
sparkrun registry add https://github.com/ursuciprian/DeepSeek-V4.1-Flash-1017-2x-DGX-Spark
sparkrun run deepseek-v4.1-flash-1017-2x-dgx-spark --hosts <head>,<worker> \
  -e DS41_MASTER=<head CX-7 IPv4> --no-follow
```

Upgrading from v1.5.0: pull the `v1.5.1` image (`ghcr.io/ursuciprian/ds41-tensorfold:v1.5.1`) and take the updated recipe; `v1.5.1` fixes template-less startup at pinned checkpoint revision `afc7aa0a` ([#25](../../issues/25)) and multimodal `image_url` prompts under tapered cone prefill ([#26](../../issues/26)). Upgrading from v1.4.0: pull the `v1.5.1` image and take the updated recipe (`TF_DSV41_PF_INDEX_SPLIT: '256'` for TP=2 replicated prefill indexer split with tapered-cone support, `TF_DSV41_SNAP_ASYNC: '1'` for non-blocking pinned snapshots, smem-staged split-N `draft_head_q4` top-K `dh_topk_split_kernel`, compacted `x3ld` active work tiles unlocking `(8, 12)` DSpark widths for `R > 16`, `attn_cuda` `cp8` overlap + direct SWA merge, PDL chains on `router_gemv`/`mhc_cuda`/`draft_head_q4`, and persistent concurrent `engram_native` reader threads). Upgrading from v1.3.0 or earlier: take the `v1.5.1` image and recipe; if upgrading from v1.0.1, build `/srv/ds41/checkpoint-d1` on both nodes first ([docs/setup.md](docs/setup.md#drafter-d1)), or set
`model:` back to `/srv/ds41/checkpoint` in your copy of the recipe.

`DS41_MASTER` is the head's address on the CX-7 link. Without it the ranks meet on the head's default-route
address, which on a Spark that address is often Wi-Fi. sparkrun pulls the image
`ghcr.io/ursuciprian/ds41-tensorfold:v1.5.1` (about 11 GB to download, 25 GB unpacked) on the first
run.

`sparkrun run` returns before the engine is ready. A cold boot takes under 2 minutes (113 s after `dropcache` on my pair with 23/23 prebuilt CUDA extensions and `TF_DSV41_LOAD_THREADS=8`, 88 s post-launch). Wait for health, then
send a request:

```sh
H=http://<head>:8888
until [ "$(curl -s -o /dev/null -w '%{http_code}' $H/health)" = 200 ]; do sleep 10; done
curl -s $H/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash-1017", "max_tokens": 2048,
  "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}]}'
```

Thinking is on by default at effort `high` (75 on the engine's 1-100 scale, the thinking-75 rows in the
benchmarks). Turn it off per request with `"chat_template_kwargs": {"thinking": false}` or, from v1.2.2, with the
top-level `"thinking": {"type": "disabled"}` that DeepSeek-style clients send (`chat_template_kwargs` wins when both
are set), or set `"reasoning_effort"` to `low`, `medium`, `high`, `max` or a number from 1 to 100.
`max_tokens` covers the reasoning and the answer together.

The server binds 0.0.0.0 with no API key. Keep it on a trusted network or put an authenticating proxy in front.
Stop it with `sparkrun stop --all`.

<details>
<summary>Paths, interfaces and other settings in the recipe</summary>

- Host paths. sparkrun fills `{model}` in the serve command from the recipe's `model:` field and mounts that
  folder at the same path. It does not fill placeholders in `executor_config.volumes`, so the recipe uses fixed
  paths: `/srv/ds41/checkpoint-d1`, `/srv/ds41/engram-shards`, `/srv/ds41/tf-state` and the seccomp profile
  `/srv/ds41/seccomp-io-uring.json`. Put the files there, make `/srv/ds41` a symlink to where they are, or edit
  those lines in your copy of the recipe.
- Drafter. `model:` is the checkpoint folder with drafter D1 laid over it ([docs/setup.md](docs/setup.md#drafter-d1)).
  Set it to `/srv/ds41/checkpoint` to serve the checkpoint's own drafter: the replies are the same, and on my pair
  prose decodes 6% to 12% slower.
- Interfaces. `NCCL_SOCKET_IFNAME=enp1s0f1np1` and `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1` are the names a DGX
  Spark uses by default. If `ip -br link` and `ibv_devices` show other names on your nodes, change them, or delete
  the two lines and let sparkrun detect them. The RoCE v2 GID index is read from sysfs on each rank at start,
  because it can change between boots.
- NCCL. `NCCL_MAX_CTAS=4` (v1.2.2) caps NCCL at 4 CTAs. NCCL then pins about 1.1 GiB less host memory per rank
  (122 MiB instead of 1,225 MiB in a two-rank test with no model), and that room is what lets long prompts fill in
  2,048-row pieces. In the same test, all-gathers of 1 to 256 MiB were no slower.
- Decode & prefill kernels. `TF_DSV41_X3LD_MTILE_FAST=1` (v1.2.3) makes `x3ld` launch the two member tiles of a work
  item next to each other above 16 rows for L2 reuse (v1.5.0 adds compacted active work-tile dispatch unlocking
  `(8, 12)` DSpark widths for `R > 16`), `TF_DSV41_X3LD_FUSED=1` (v1.2.4) fuses prep/gate-up/bf16 down combine,
  `TF_DSV41_DENSE_V3_SK3='opt'` (v1.4.0) keeps `dense3` at 1 wave (80 CTAs) across both `M <= 16` and `M = 17..32`,
  `TF_DSV41_PDL='seg,single,triton,experts'` overlaps tail kernels across `router_gemv`, `mhc_cuda`, and
  `draft_head_q4`, `TF_DSV41_PF_INDEX_SPLIT='256'` splits replicated prefill indexer selection across TP ranks on
  windows `>= 256` rows, and `TF_DSV41_SNAP_ASYNC='1'` writes prompt snapshots asynchronously into reusable pinned
  host buffers (all `sm_121` kernels compile with `0` spills; exactness 32/32 vs serial and `C8 == C1`).
- Sampler. Requests that send no sampler get T 1.0, top_p 0.95, top_k 0. DeepSeek's card sampler (T 1.0, top_p 1.0)
  works on the GPU via `TF_DSV41_GPU_SAMPLE=1` (and 2-kernel Triton `local_best_dev` from v1.4.0), while
  `TF_DSV41_SPEC_NUCLEUS=1` enables speculative DSpark overlap on the default `top_p=0.95` sampler too (`99.0%` hit
  rate in v1.5.0 alongside `98.5%` on `serve`).
- Context 262,144 tokens, 8 sequences in parallel (aggregate decode still rises from C4 to C8 on my pair), FP8 KV
  cache, a shared KV pool of 1,048,576 tokens: 4 sessions at full context, or 8 whose prompt plus `max_tokens`
  stays under about 131,000 tokens each ([#8](../../issues/8)).
- seccomp. The Engram gate runs in a C worker that reads rows with io_uring (`TF_DSV41_ENGRAM_CGATE=1`). Docker's
  default seccomp profile refuses io_uring, so the recipe points the container at
  [recipes/seccomp-io-uring.json](recipes/seccomp-io-uring.json): Docker's default profile plus `io_uring_setup`,
  `io_uring_enter` and `io_uring_register`, nothing else. Copy it to `/srv/ds41/seccomp-io-uring.json` on both
  nodes. Without the `security_opt` line the worker is meant to fall back to a pool of pread threads; I have not
  booted that configuration.
- Depth policy. The recipe uses `TF_DSV41_CALIB: real` (calibrating and caching per-row verify/draft timings in
  `/cache/runtime/dsv41-calib` on boot) with `TF_DSV41_DEPTH: ratio`, `TF_DSV41_DEPTH_JOINT: '2'`,
  `TF_DSV41_DRAFT_ROWS_ADAPT: '1'` (`5` draft rows at `<= 2` slots, `4` rows at `>= 3` slots), and the Hadamard
  uint4 draft head (`TF_DSV41_DRAFT_HEAD: 'q4'`, `TF_DSV41_DRAFT_Q4_CUDA: '1'`).
- Metrics. `GET /metrics` on port 8888 returns Prometheus text: requests, errors, prompt, completion and cached
  tokens, decode rounds, drafted and accepted draft tokens, decode and prefill seconds.

</details>

### Shared servers

By default (no tenant env vars set), snapshots are shared across requests for one user or one trusted team: a request whose system prompt and tools match an earlier one resumes from a snapshot at the end of that part (`TF_DSV41_PREFIX_SHARE`), and a prompt that continues an earlier conversation resumes from that conversation's snapshot in the session store.

From v1.4.0 ([#13](../../issues/13)), multi-tenant servers behind an authenticating proxy can keep full agentic and multi-turn snapshot speedups without cross-tenant reuse or TTFT side channels by setting a per-tenant scope key:

- `TF_DSV41_TENANT_HEADER: 'X-Tenant-Id'` (or `'Authorization'` — `Bearer` scheme stripped, hashed with `BLAKE2b-128`)
- `TF_DSV41_TENANT_USER: '1'` (fall back to the OpenAI request body `"user"` field when no header is present)
- `TF_DSV41_TENANT_SALT: '<secret>'` (HMAC/keyed `BLAKE2b-128` salt; request logs emit only an 8-hex digest)
- `TF_DSV41_TENANT_REQUIRED: '1'` (reject unauthenticated requests lacking a tenant identifier with HTTP 401)

When active, the tenant scope partitions the RAM session store, disk session tier, shared-prefix snapshots and in-flight coalescing (`_mark`), `ReasoningMemory`, `PromptTokens` memoization, and image decode/tower caches (`vision_prep`, `vision`). Alternatively, setting `TF_DSV41_SESSIONS: '0'` disables the session store and shared-prefix snapshots altogether. Two read-only model/grammar caches (the Engram NVMe row cache and compiled grammar cache) remain shared across requests.

## v1.5.1 against v1.5.0

v1.5.1 is a bug-fix patch over `v1.5.0` (`fc77907`, image `ghcr.io/ursuciprian/ds41-tensorfold:v1.5.1`, digest `sha256:e7e2f5811d5842bcdf83ef76e4a69c4b1a628a11ea9d8a954304c41fc88921a3`). No CUDA kernels or recipe env knobs changed; all `v1.5.0` speed tables carry forward bit-exact:

- **Template-less startup at pinned revision `afc7aa0a` ([#25](../../issues/25))**: `Dsv41App` passes `load_template=False` to `glm5_next.spark.server.App`, avoiding `RuntimeError: No chat template found` when serving checkpoints without `chat_template.jinja` or `tokenizer_config.json["chat_template"]` (`Dsv41App` formats prompts with DeepSeek's `encoding/encoding.py`). Verified live on TP=2 against a template-less checkpoint view (`125 s` dropcache boot, `96 s` post-launch).
- **Multimodal `image_url` under tapered cone prefill ([#26](../../issues/26))**: `cone._trim` now trims `st.image` via `vision.trim(win, k)` (`pos`, `vids`, `keep`, plus an empty-position guard in `vision.moe`) so inline `bias_vl` MoE layers stay aligned as decoder rows taper under `TF_DSV41_IMAGES: 'native'` + `TF_DSV41_CONE_TAPER: '1'` (both sub-cone `145 <= n <= 2,560` and full-cone `> 2,560` prompts). Verified by `124` GB10 container pytests (TP=1 & TP=2 tapered vs untapered bit-exactness) and live TP=2 streamed `image_url` chats (`210`, `4,385`, and `4,381` prompt tokens, `0` errors), plus `32/32` token-identical exactness vs `v1.5.0` and `C8 == C1`. Details in [BENCHMARKS.md](BENCHMARKS.md#2026-12-08-v151-release-recipe).

## v1.5.0 against v1.4.0

v1.5.0 updates the engine (`b377dbb`, image `ghcr.io/ursuciprian/ds41-tensorfold:v1.5.0`, digest `sha256:3a4aa09d4463059c4894a9217ef521be77aa0efbc2898bd07324b57d8ab8368e`) with PDL tail overlap, split-N `draft_head_q4` top-K, compacted `x3ld` active work tiles, `attn_cuda` overlap, TP=2 replicated prefill indexer split, and async pinned snapshots:

- **Programmatic Dependent Launch (PDL) chains & decode kernels**: `router_gemv` PDL tail (`R <= 16` under `PDL=experts`), `mhc_cuda` `site1`/`site2` PDL wait + `finish` `launch_dependents`, `draft_head_q4` PDL across `dh_rot_kernel -> dh_gemv_kernel -> dh_topk_split_kernel`, compacted `x3ld` active work-tile dispatch unlocking `(8, 12)` DSpark widths for `R > 16` in `routed_fused`, and `csa2/attn_cuda` `cp8` overlap + direct SWA merge (`-2.2` to `-3.2 us/layer`) + `topk_cuda` `nvis` bound / `index.scores` `FILL_PAD` skip. `thinking-75` rises to **80.21 / 127.74 / 160.51 tok/s** at C1/C4/C8 (`+1.1%` / `+1.4%` / `+0.8%`), `prose` reaches **52.70 / 136.32 tok/s** at C1/C8 (`+1.5%` at C8), and `code` reaches **97.25 / 142.32 / 181.69 tok/s** (`-57%` C1 TTFT `0.42 -> 0.18 s`, `base` C4/C8 `143.82 / 182.35 tok/s`).
- **Smem-staged split-N `draft_head_q4` top-K (`dh_topk_split_kernel`)**: 1 DRAM read per logit column for `N <= 131,072` (`SLICE_MAX=8192`, `NS <= 16`) with exact tie-breaking (`3.6–4.4x` faster top-K at `R = 4..24` on GB10), cutting calibrated `verify` at 2–8 rows to `26.9 / 36.1 / 50.4 ms` while maintaining **`98.65%`** cumulative speculative DSpark reuse (`7,241 / 7,340`).
- **`TF_DSV41_PF_INDEX_SPLIT: '256'`, `TF_DSV41_SNAP_ASYNC: '1'`, & persistent Engram reader pool**: splits prefill indexer scoring & selection across TP ranks on windows `>= 256` rows with tapered-cone compatibility, copies prompt snapshots asynchronously into reusable pinned host buffers, and keeps persistent `engram_native` reader threads (`PF_MAX_JOBS=8`). Cold prefill rises to **848.9 tok/s at 512 (`+20.5%`, `0.61 s` TTFT)**, **1,121.7 at 1K (`+5.8%`, `0.89 s`)**, **2,582.3 at 32K (`+1.1%`)**, and **2,597.7 tok/s at 128K (`+5.9%`, `-3.00 s` TTFT)**.

All `sm_121` CUDA kernels compile with `0` stack frame and `0` register spills (`484 + 6` tests passed, `32/32 match 1.000` vs `v1.4.0` serial & `C8 == C1`). Tables in [BENCHMARKS.md](BENCHMARKS.md#2026-12-01-v150-release-recipe).

## v1.4.0 against v1.3.1

v1.4.0 updates the engine (`695bc91`, image `ghcr.io/ursuciprian/ds41-tensorfold:v1.4.0`) to eliminate speculative DSpark drops across multi-slot and nucleus-sampled rounds (`#4`), resolve the `dense3` C1 vs C8 wave-quantization tradeoff, add per-tenant cache isolation (`#13`), and reclaim post-load GPU/host workspaces before memory admission (`#11`):

- **Speculative DSpark reuse (`98.74%`), stacked `ingest_many`, & 2-kernel GPU sampling (`#4`)**: subset-capable `Spec.take` + `Drafter.tree_of` reuse speculative DSpark passes when active slots shrink (`C8 -> C7`, `FIRST_SERIAL`, suffix `lookup`) without penalizing `Spec.rate`, while `TF_DSV41_SPEC_NUCLEUS: '1'` turns on speculative DSpark overlap for the server's default `T=1.0, top_p=0.95` sampler (`98.99%` hit rate across `2,577` rounds vs `0%` in `v1.3.1`; `98.57%` on `serve`). Stacked row-mode `Drafter.ingest_many` replaces `3K` per-slot KV stores with `1` `RowWin` store per block (`4.57x` faster commit on the GPU harness), and 2-kernel Triton `keyed_gpu.local_best_dev` + pure-keyed TP fast path eliminate `[n, 64640]` `float64` (`55 MB`) DRAM materialization and `18` candidate-gather/fetch launches + `1` RoCE exchange per round.
- **`TF_DSV41_DENSE_V3_SK3: 'opt'`, single-atomic `lanes_linear2_kernel`, & `engram` decode kernels**: sets `o: (3, 4), wob: (2, 4)` (`80` CTAs = **1 single wave on GB10 across both `M <= 16` and `M = 17..32`**) paired with a fused single-fence/single-atomic `tile_epilogue` (`0` spills on `sm_121`), `dense3` `Lanes`-repacked `engram.wkv` (`196.6 MB`), and `4x` CTA `engram_dec._fuse_dec` + `PDL`. Raw 32-row verify drops from `119.0 ms` (`pub131`) / `115.1 ms` (`SK3=1`) to **`113.70 ms`**, lifting **`thinking-75` to `79.33 / 126.00 / 159.21 tok/s` at C1/C4/C8 (+5.7% / +4.0% / +6.0% vs `pub131`)**, **`prose` to `52.37 / 103.48 / 134.26 tok/s` (+3.3% / +5.5% / +3.1%, `-22%` C4 TTFT)**, and **`2K / 4K` cold prefill to `1,392.4 / 1,826.3 tok/s`** while keeping `code` C1/C4/C8 at parity (`98.78` warm / `141.30` / `181.69 tok/s`).
- **Per-tenant isolation (`#13`) & post-load workspace/graph reclaim (`#11`)**: adds `TF_DSV41_TENANT_HEADER` / `_USER` / `_SALT` / `_REQUIRED` across every session, prefix, reasoning, token, and vision cache; extends `Executor._reclaim` to evict lazy row/draft CUDA graphs and release `prefill_mm`, `x3gm`, `fwd.stage`, and host workspaces (`torch.cuda.empty_cache()` + `malloc_trim`) while crediting already-allocated CUDA GEMM workspaces in `memory.prefill_price`; and reports HTTP 503 refusals with their error body in `gate/fidelity_probe.py`. Tables in [BENCHMARKS.md](BENCHMARKS.md#2026-12-01-v140-release-recipe).

## v1.3.1 against v1.3.0

v1.3.1 updates the engine (`f7a7970`, image `ghcr.io/ursuciprian/ds41-tensorfold:v1.3.1`) to close the sub-2.5K prefill cliff, fix EXL3 `suh` scale inversion in the 4-bit Hadamard DSpark draft head, and add low-row DSpark / trunk decode overlap:

- **Sub-cone prefill taper (`<= 2,560` tokens) & indexer short-circuit**: extends `cone.start` so prompts shorter than `CONE + 16` (`145 <= n <= 2,560` tokens) still taper upper decoder layers under `TF_DSV41_FULL_CONE: '1'` + `TF_DSV41_CONE_TAPER: '1'` (`-38.2%` decoder layer-rows at `2K`, bit-exact cold and resumed), and skips indexer projections + scoring when `nvis_max <= topk` (`512`). Cold prefill rises to **745.4 tok/s at 512 (`0.67 s` TTFT, +3.2% vs v1.3.0 / +15.4% vs v1.2.4)**, **1,045.8–1,065.0 tok/s at 1K (`0.94–0.96 s` TTFT, +12.0% to +14.1% vs v1.3.0 / +36.5% vs v1.2.4)**, **1,343.3–1,347.4 tok/s at 2K (`1.54 s` TTFT, +31.7% to +32.1% vs v1.3.0)**, and **1,820.1 tok/s at 4K (`2.26 s` TTFT, +30.7% vs v1.2.4 / +51.1% vs v1.2.3)**, while 32K (`2,574.0 tok/s`) and 128K (`2,485.7 tok/s`) stay at parity.
- **DSpark `DraftHeadQ4` scale fix & `R <= 16` drafter fast path**: fixes `w * sg` → `w / sg` in `DraftHead.probe_striped_cuda` (`TF_DSV41_DRAFT_HEAD: 'q4'`, `TF_DSV41_DRAFT_Q4_CUDA: '1'`), restoring `77.4%` draft acceptance (matching the 6-bit head's `77.0%`) while cutting calibrated DSpark pass latency from `3.38 ms` to **`3.07 ms`** and commit ingest (`slot`) to **`1.16 ms`** via `lanes`-repacked `main_proj` (`2.35x–3.42x`), TP column-split `TF_DSV41_DSPARK_PROJ_SPLIT: '1'` (`R <= 16`), 3-launch fused `TF_DSV41_EXPERT_LOADS_DRAFT: '1'` (`R <= 16`), and direct `bf16` MoE partials.
- **Trunk decode overlap & SWA `attn_cuda`**: launches `1` CTA instead of `5` on SWA-only layers (`L0, L1, mtp.0..2` via `ncomp=0`), overlaps `mhc_cuda` `finish()` (`TF_DSV41_MHC_PDL: '1'`), enables 3-stage `x3ld` `PDL=experts` at `R <= 16`, bypasses `16,384`-key `reindex` padding in decode below `16K` context, warms `R=1` context buckets `1,2` at boot (`TF_DSV41_GRAPH_WARM_BUCKETS: '1,2'`), and sets `TF_DSV41_DENSE_V3_SK3: 'all'`. `code C1` rises to **99.33 tok/s (`0.22 s` TTFT, +3.0% vs v1.3.0 / +4.5% vs `rc-full`)** with `code C8` at **182.09 tok/s (`0.48 s` TTFT)** and `thinking-75 C4` at **121.13 tok/s** (setting `TF_DSV41_DENSE_V3_SK3: '1'` trades C1 peak for `154.58 tok/s` on `thinking-75 C8`). Tables in [BENCHMARKS.md](BENCHMARKS.md#2026-12-01-v131-release-recipe).

## v1.3.0 against v1.2.4

v1.3.0 updates the engine (`9ff1e0e`, image `ghcr.io/ursuciprian/ds41-tensorfold:v1.3.0`) and focuses on low-context prefill (`512`–`4,096` tokens), C4/C8 time to first token, target `lm_head` / DSpark boundary cost, and non-splitting in-piece prompt snapshots:

- **Low-context prefill (`pfdense`, `x3gm`, side-stream shared expert)**: multi-tier `pfdense` (`BM=32/64` at `m <= 128`, `TF_DSV41_PF_DENSE_TINY: '64'`) with single-crossing `PDL` capped at `m <= 256`, `BM=16` `(6,5)` `x3gm` tiles (`rows <= 160` in `/opt/tf-cache/gm-tune-1017.json`), and `TF_DSV41_PF_SHARED_SIDE: '256'`. Cold prefill rises to **722.6 tok/s at 512 (+11.8%)**, **933.7 tok/s at 1K (+19.7%)**, and **1,794.4 tok/s at 4K (+28.9% vs v1.2.4, +49.0% vs v1.2.3; 2.27 s TTFT)** while keeping 16K–128K within 1% (`2,576.2 tok/s` at 32K, `2,476.2 tok/s` at 128K).
- **Target `lm_head` (`dense3` `lanes`), adaptive draft rows, DSpark `mhc_cuda`, and PDL ordering**: bit-exact `lanes`-repacked `lm_head` on `dense3` `WIDE=1` (`0 B` extra RAM, `1.44x–1.50x` faster at `M=20..32`), `TF_DSV41_DRAFT_ROWS_ADAPT: '1'` (`5` draft rows at `<=2` slots, `4` rows at `>=3` slots so C8 stays inside single-pass `32`-row `dense3` `WIDE`), out-of-place `mhc_cuda` on DSpark `R <= 12` boundaries (`1.67x–2.62x`), and coherent `pdl_wait()` ordering in `x3ld` / `mhc_cuda`. Short-prompt C4/C8 TTFT drops **10% to 32%** across `code`, `prose`, and `thinking-75`, with `prose` rising to **100.86 tok/s at C4 (+2.8%)** and **132.87 tok/s at C8 (+0.7%)**.
- **In-piece prompt snapshots (`TF_DSV41_SNAP_IN_PIECE: '1'`) & `110 s` cold boot**: captures session and shared-prefix KV + recurrent state inside continuous prefill pieces without splitting a prompt into extra cone flushes (`4.7x` faster replay on non-16-aligned prompts: `3.85 s -> 0.82 s`), paired with `TF_DSV41_PREFETCH_PREFIX: '1'` and all 23 GB10 CUDA extensions prebuilt into `/opt/tf-cache/cuda` (`110 s` cold boot after `dropcache`). Tables in [BENCHMARKS.md](BENCHMARKS.md#2026-12-01-v130-release-recipe).

## v1.2.4 against v1.2.3

v1.2.4 updates the engine (`20b5899`, image `ghcr.io/ursuciprian/ds41-tensorfold:v1.2.4`) and enables the GB10 CUDA kernel and prefill improvements across decode, prefill, boot, and multi-turn session caching:

- **Prefill MoE (`x3gm`) & cone taper**: 128-byte aligned `LDGSTS.E.BYPASS.128` shared memory (`0x510 -> 0x400`), 3-kernel CUDA pass planner, 8-warp `GM_DN1` below 48 members/expert, and `TF_DSV41_CONE_TAPER: '1'`. Cold prefill rises to **1,392.6 tok/s at 4K (+15.6%)**, **2,462.7 tok/s at 16K**, **2,591.4 tok/s at 32K (+27.2%)**, and **2,481.3 tok/s at 128K (+16.0%)**.
- **Decode attention (`dense3`), PDL, 32-row `mhc_cuda`, and fused MoE (`x3ld`)**: coherent `ld.global.u32` ordering after `griddepcontrol.wait` (`TF_DSV41_PDL: 'seg,single,triton'`), `SK=3` `wo_a` wave-matched split (`TF_DSV41_DENSE_V3_SK3: '1'`), 1-pass 17-32 row `dense3` (`TF_DSV41_DENSE_V3_WIDE: '1'`), 32-row single-launch `mhc_cuda` (`TF_DSV41_MHC_CUDA_ROWS: '32'`, `TF_DSV41_MHC_FIN_CTAS: '16'`), wide pick grouping (`TF_DSV41_GROUP_WIDE: '1'`), and 3-launch fused decode MoE (`TF_DSV41_X3LD_FUSED: '1'`). Aggregate C8 decode rises to **184.04 tok/s on code (+6.5%)**, **157.54 tok/s on thinking-75 (+10.6%)**, and **131.90 tok/s on prose (+4.4%)**, with C1 rising +1.2% to +2.5%.
- **Fast turn snapshots & parallel boot**: `TF_DSV41_FAST_TURN_SNAP: '1'` caches assistant replies in RAM across multi-turn chats under the fast prefill tag, and `TF_DSV41_LOAD_THREADS: '8'` cuts cold boot from **311 s to 113 s**. Tables in [BENCHMARKS.md](BENCHMARKS.md#2026-11-30-v124-release-recipe).

## v1.2.3 against v1.2.2

v1.2.3 adds one recipe line, `TF_DSV41_X3LD_MTILE_FAST: '1'`, and a new image (engine commit `1e23063`). The weights,
drafter D1 and every other setting stay as in v1.2.2.

Above 16 rows in a decode window (C4 and C8 with drafts), the routed-expert kernel splits an expert's rows into two
member tiles, and the shared expert always has more than 16 rows. In v1.2.2 the member tile is the slowest index of
the launch grid, so the second tile reads the same expert weights a whole slab of work later, when they have likely left L2. With the new
line the two tiles are adjacent programs, and the second read can come from L2. Each work item runs the same code
over the same K range into the same output rows, so the result is bit-identical, which a GPU test checks bit for bit
on the real layer shapes. The image also carries a second decode option (`TF_DSV41_ROUTER_TILE4`) that did not pass
my kernel step and stays off; the recipe does not set it.

| Decode, aggregate tok/s | C | v1.2.2, boot 1 / 2 | v1.2.3, boot 1 / 2 | Change, mean of 2 boots |
|---|--:|--:|--:|--:|
| code | 4 | 136.02 / 136.53 | 138.73 / 137.43 | +1.32% |
| code | 8 | 167.86 / 170.15 | 173.35 / 171.83 | +2.12% |
| prose | 8 | 124.95 / 122.16 | 127.20 / 126.25 | +2.57% |
| thinking-75 | 8 | 138.90 / 140.63 | 143.44 / 142.86 | +2.42% |

<sub>8 short prompts per workload, 512 tokens (reasoning included for thinking-75), T=1.0 top_p 1.0, median of 2 runs
per boot. Boots alternated v1.2.2, v1.2.3, v1.2.3, v1.2.2 settings on one image. These four cells were called better
beyond noise by the comparison script; no cell was called worse. C1 cells moved +0.1% to +0.6%, within noise.</sub>

Prefill on real text, time to first token on a short prompt, agentic C8 and eight 124K-token prompts at once were
not worse beyond noise. Tables in [BENCHMARKS.md](BENCHMARKS.md#2026-11-15-v123-release-recipe).

## v1.2.2 against v1.2.1

v1.2.2 adds one recipe line, `NCCL_MAX_CTAS: '4'`, and a new image (engine commit `bd99990`). The weights, drafter D1
and every other setting stay as in v1.2.1.

- More room for prefill. NCCL's first exchange pins 128 buffers of 9.2 MiB per rank, 1,225 MiB in all. With 4 CTAs it
  pins 122 MiB. The engine picks the prefill piece size per round from free memory: 2,048 rows when there is room,
  1,024 otherwise. On v1.2.1 that choice landed either way from boot to boot; with the extra 1.1 GiB every 32K and
  128K prompt in the A/B ran at 2,048 rows. Under concurrency the gain is larger, because several prompts fill at once
  and memory is tighter: agentic C8 wall time fell 19% to 26% and eight 124K-token prompts sent together finished in
  465 to 467 s instead of 642 to 695 s. The lowest MemAvailable on rank 0 during those eight prompts rose from 6.0 and
  6.3 GiB to 7.2 and 7.3 GiB. Prefill stays exact: only NCCL's channel count changes.
- Top-level thinking switch. `"thinking": {"type": "disabled"}` or `"enabled"` at the top level of a request now
  turns reasoning off or on. v1.2.1 ignored the field, so a client that sends only that field got reasoning anyway.
  `chat_template_kwargs.enable_thinking` still wins when both are set.
- Prefill logging. Each prompt's log line now gives the piece sizes it ran at (`[dsv41 pfrows]`), and
  `TF_DSV41_MEMPROBE_LOW=N` logs the free memory at each round's peak every N seconds. The probe is off unless set;
  the recipe does not set it.

| Agentic, C8 | v1.2.1, boot 1 / 2 | v1.2.2, boot 1 / 2 | Wall change | Median TTFT, v1.2.1 → v1.2.2 |
|---|--:|--:|--:|--:|
| 8K prompts | 186.3 / 186.0 s | 151.3 / 145.6 s | -18.8% / -21.7% | 33.6 → 19.1 s / 28.0 → 16.8 s |
| 16K prompts | 255.5 / 252.9 s | 188.8 / 187.7 s | -26.1% / -25.8% | 41.8 → 24.0 s / 51.7 → 22.0 s |
| 32K prompts | 535.8 / 522.9 s | 411.7 / 419.9 s | -23.2% / -19.7% | 118.5 → 53.1 s / 102.2 → 59.2 s |

<sub>24 agentic prompts per bucket, 8 at a time, up to 1,024 new tokens, 75% greedy and 25% at T=1.0 top_p 1.0.
Boots alternated v1.2.1, v1.2.2, v1.2.2, v1.2.1 settings on one image; each v1.2.2 boot is compared with the v1.2.1
boot next to it. One run per bucket per boot, buckets in the order 8K, 16K, 32K on every boot, so the later buckets
start with the earlier buckets' system-part snapshots on both settings. Replies text-identical on all 144 requests.
Both settings ran with the memory probe on (`TF_DSV41_MEMPROBE_LOW=30`), which the recipe leaves off.</sub>

One prompt at a time, prefill ran 2,000 to 2,066 tok/s at 32K and 2,084 to 2,152 at 128K on every request on the
v1.2.2 settings. On v1.2.1 settings one boot ran 1,603 to 1,806 tok/s (5 of 6 prompts at 1,024 rows) and the other
1,849 to 2,116 (all at 2,048 rows). Chat time to first token on a short prompt was 0.303 and 0.307 s against 0.368
and 0.335 s. No decode cell was worse beyond noise. Tables in [BENCHMARKS.md](BENCHMARKS.md#2026-11-09-v122-release-recipe).

## v1.2.0 against v1.1.0

v1.2.0 changes the engine (commit `21090db`). The drafter, the weights and the v1.1.0 recipe settings stay; the recipe
adds one line, `TF_DSV41_PREFIX_SHARE: '1024'`, which is the new engine default written out. Both changes give the
same tokens: the agentic replies, which resume from snapshots, matched v1.1.0 on 144 of 144 requests; the gate's
shared-prefix lane returned 16 of 16 codes exact, and the exactness lane matched the 2026-10-19 recipe 32 of 32 at
C1 and C8.

- Shared-prefix snapshots. When a prompt's system part (the system prompt and tool definitions before the first user,
  assistant or reminder token) is 1,024 tokens or more and matches a stored entry or a prompt in flight, the engine
  also saves a snapshot at the end of that part. The next request over the same system prompt and tools resumes there
  instead of prefilling it again. Agent clients send the same long system prompt with every request, so under
  concurrency this cuts prefill work and queueing. `TF_DSV41_PREFIX_SHARE` sets the minimum length; the default is
  1024 and `0` turns it off (see [Shared servers](#shared-servers)).
- Admission reclaim. Before the engine refuses a request for lack of memory (HTTP 503), both ranks drop the grammar
  compiler caches, collect garbage and return freed heap to the system, then check again. Refusal messages now include
  both ranks' usable memory and the price of the request ([#11](../../issues/11)).

| Agentic, C8 | v1.1.0, boot 1 / 2 | v1.2.0, boot 1 / 2 | Wall change | Median TTFT, v1.1.0 → v1.2.0 |
|---|--:|--:|--:|--:|
| 8K prompts | 208.8 / 184.2 s | 178.2 / 173.3 s | -14.7% / -5.9% | 44.1 → 31.6 s / 36.1 → 25.6 s |
| 16K prompts | 333.0 / 328.7 s | 249.5 / 248.6 s | -25.1% / -24.4% | 75.1 → 50.1 s / 67.1 → 48.5 s |
| 32K prompts | 593.2 / 588.0 s | 519.2 / 517.4 s | -12.5% / -12.0% | 164.4 → 119.8 s / 139.8 → 106.8 s |

<sub>24 agentic prompts per bucket (multi-turn coding-agent and tool sessions), 8 at a time, up to 1,024 new
tokens, 75% greedy and 25% at T=1.0 top_p 1.0. Boots alternated v1.1.0, v1.2.0, v1.2.0, v1.1.0; each v1.2.0 boot is
compared with the v1.1.0 boot next to it. One run per bucket per boot. The buckets ran in this order on each boot,
so the 16K and 32K buckets on v1.2.0 began with the 8K bucket's system-part snapshots stored; on a fresh boot they
would gain less. Replies text-identical on all 144 requests.</sub>

Short-prompt decode, prefill on real text and time to first token on a short prompt were not worse beyond noise when
pooled over both boots, and time to first token on `/v1/completions` was 2.3% lower (beyond the 1% floor). On one of
the two boots the chat time to first token was 3.5% higher (0.317 against 0.304 to 0.308 s). Tables in
[BENCHMARKS.md](BENCHMARKS.md#2026-10-28-v120-release-recipe). The comparison of v1.1.0 with v1.0.1 is in
[BENCHMARKS.md](BENCHMARKS.md#against-v101).

## Performance

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/decode-dark.svg"><img src="docs/img/decode-light.svg" alt="Aggregate decode tok/s vs concurrent requests 1, 4, 8 for code, prose and thinking-75, T=1.0 top_p 1.0, v1.5.0, 2026-12-01. End values labelled." width="420"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/prefill-dark.svg"><img src="docs/img/prefill-light.svg" alt="Prefill tok/s vs prompt length 4K, 32K, 128K: exact kernels C1 (2026-10-18), fast kernels C1 and C4 (2026-10-21) on a repeated paragraph, and real text C1 on v1.5.0 (2026-12-01). End values labelled." width="420"></picture>

<sub>Left: aggregate decode tok/s by concurrency, v1.5.0 recipe on 2026-12-01 (`serve` sampler `T=1.0 top_p 1.0`, `ds41-gate/bench.py`), 8 short prompts per workload, 512 max tokens (reasoning included for thinking-75), median of 2 repeats. Right: prefill tok/s by prompt length, one request (C1) or four at once (C4, aggregate), fresh nonce per prompt so nothing comes from a prefix cache. The exact and fast kernel lines use one paragraph repeated (2026-10-18 and 2026-10-21, median of 3); the grey line is real text C1 on v1.5.0 (2026-12-01, median of 3 runs).</sub>

On `v1.5.0`, aggregate decode goes from `97.3 tok/s` at C1 to `181.7 tok/s` at C8 on code (`182.4 tok/s` on `base` `top_p=0.95`), `80.2 -> 160.5 tok/s` on thinking-75, and `52.7 -> 136.3 tok/s` on prose. On real text, cold prefill runs `849 tok/s` at 512, `1,122` at 1K, `1,410` at 2K, `1,677` median at 4K (`1,826` on v1.4.0, repeat 3 `1,899`), `2,582` at 32K, and `2,598 tok/s` at 128K (matching or exceeding the repeated-paragraph `fast kernels` baseline at 32K–128K). Full tables for every concurrency and length: [BENCHMARKS.md](BENCHMARKS.md#2026-12-01-v150-release-recipe).

## Quality gate

The full release gate passed on the `v1.2.3` image with drafter D1 on 2026-11-15 at DeepSeek's card sampler (`T=1.0, top_p 1.0`), and every subsequent release through `v1.5.1` verified zero-spill kernel compilation (`484 + 6` pytest & interpreter checks on `v1.5.0`, plus `124` multimodal/serving GB10 container pytests on `v1.5.1`), thinking-switch isolation (`{"disabled": 0, "enabled": 58, "default": 58}`, `'391'`), `32/32` token-identical exactness (`v1.5.1` vs `v1.5.0` serial and `C8 == C1`), and post-benchmark memory floor headroom (`7.68 GiB` rank 0, `9.11 GiB` rank 1).

| Check | Result |
|---|---|
| Reasoning on and off, tool turn, tool-result-only turn, forced tool call | pass (forced call 3 of 3) |
| Hardmode agentic tool-use suite, T=1.0 | 93 (bar 88); v1.2.2: 93 |
| Identifier fidelity, six depths, prompts of 15,940 to 247,292 tokens | 20 of 20 exact at every depth; two more runs at 16,072 and 241,157 tokens on the same boot, 20 of 20 at both depths in both runs |
| Shared prefix, 4 concurrent chats | 16 of 16 exact |
| Long session, long decode to the 32,768-token cap | no loop |
| Corruption | 0 corrupted characters |
| Exactness against the 2026-10-19 recipe, 32 sequences at C1 and at C8 | token-identical, 32 of 32 each |
| Greedy C1 replies against the v1.0.1 image, 27 replies | text-identical, 27 of 27 |
| Top-level thinking switch, disabled / enabled / no field | release boot of the published recipe: 0 / 57 / 57 reasoning characters, same answer, identical to the v1.2.2 gate boot |
| Agentic replies against v1.2.2 settings, 144 requests over two boot pairs (2026-11-15) | text-identical, 144 of 144 |
| Fast prefill vs exact kernels, logits over 16,376 teacher-forced positions (2026-10-19) | top-1 agreement 0.9982 (bar 0.995), mean KL 7.8e-4 (bar 1e-3) |

Lowest MemAvailable over that boot, the two extra fidelity runs and eight 124K-token prompts at once included: 7.0 GiB
on rank 0, 8.4 GiB on rank 1 (sampled every 20 s).

At 241K to 247K tokens the fidelity probe has had an intermittent miss on v1.1.0, and it is a memory limit, not a
wrong answer: in 2 of 17 runs at that depth, 3 or 4 items got no answer because the server refused exactly that many
requests (HTTP 503) after heavier probes on the same boot. No item came back wrong. On v1.2.0 the engine reclaims
host caches on both ranks before it refuses. On a diagnostic boot with the floor raised so that a cold 248K prompt
could not fit, the reclaim ran 54 times and freed 0 to 0.24 GiB on rank 0 each time, and 3 of the 54 requests were
then admitted. From v1.4.0 ([#11](../../issues/11)), `Executor._reclaim` also evicts lazy row/draft CUDA graphs and releases `prefill_mm`, `x3gm`, `fwd.stage`, and host workspaces (`torch.cuda.empty_cache()` + `malloc_trim`), `memory.prefill_price` credits already-allocated CUDA GEMM workspaces so persistent buffers are not double-counted against `MemAvailable`, and `gate/fidelity_probe.py` reports any HTTP 503 admission refusals with their full error body instead of folding them into `no_call` (still failing the gate). Details
per lane: [BENCHMARKS.md](BENCHMARKS.md#gate) (v1.2.3), [BENCHMARKS.md](BENCHMARKS.md#gate-1) (v1.2.2),
[BENCHMARKS.md](BENCHMARKS.md#gate-2) (v1.2.0) and [BENCHMARKS.md](BENCHMARKS.md#gate-3) (v1.1.0). The gate is in [gate/](gate/) and talks to the server
over the OpenAI API only.

## History

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/history-dark.svg"><img src="docs/img/history-light.svg" alt="Decode C1 code, decode aggregate C8 code and prefill C1 32K on 2026-10-18 (baseline), 2026-10-19 and 2026-10-21 (v1.0.0). Values labelled." width="640"></picture>

<sub>2026-10-18: baseline with exact prefill kernels, decode at T=1.0 top_p 0.95. 2026-10-19: fast prefill kernels
(tuned grouped GEMM, 2048-row chunks) and the GPU sampler, decode at T=1.0 top_p 1.0. 2026-10-21, v1.0.0: ratio
depth policy with a measured round table, cheaper verify rows, decode at T=1.0 top_p 1.0. Median of 3 each, on a
repeated-paragraph prompt for prefill. v1.1.0 is not in this chart: its C1 cells use two prompts instead of three
and its prefill uses real text, so the bars would not compare; v1.2.0 is left out for the same reason.
[BENCHMARKS.md](BENCHMARKS.md#against-v101) compares v1.1.0 with v1.0.1.</sub>

## Hardware and storage

- 2x DGX Spark: GB10, 128 GB unified memory each. The engine allocates about 100.6 GiB per rank.
- ConnectX-7 back to back, both RoCE functions in use (`rocep1s0f1`, `roceP2p1s0f1`).
- Kernel `6.17.0-1032-nvidia` on both nodes. In earlier work on this pair, `7.0.0-1019-nvidia` broke NCCL memory
  registration once about 85 GB per node was GPU-resident.
- Local NVMe on each node, because the engine reads Engram rows from disk with O_DIRECT during decode:

| What | Size | Where |
|---|--:|---|
| EXL3 2.9 bpw checkpoint | 197 GiB | both nodes |
| Drafter D1 overlay and index (the rest of `checkpoint-d1` is hard links) | 0.5 GiB | both nodes |
| Packed Engram shards (2 files per rank) | 94.4 GiB | both nodes, each its own rank's files |
| Engram source shards 47 and 48 | 190 GiB | the node that packs; delete after packing |
| Rank 1's packed shards, staged for the copy | 94.4 GiB | the node that packs; delete after the copy |
| Engine image | 23 GiB | both nodes |

- Free memory is tight on unified memory. Run the nodes headless and keep at least 5 GiB MemAvailable;
  [docs/setup.md](docs/setup.md#memory) has the details.

## Status

- Recipe: the v1.5.1 settings in [recipes/deepseek-v4.1-flash-1017-2x-dgx-spark.yaml](recipes/deepseek-v4.1-flash-1017-2x-dgx-spark.yaml).
- Benchmarks & verification: `#25` and `#26` verified on the two DGX Sparks on 2026-12-08 ([BENCHMARKS.md](BENCHMARKS.md#2026-12-08-v151-release-recipe)); speed tables measured on `v1.5.0` with drafter D1 on 2026-12-01 ([BENCHMARKS.md](BENCHMARKS.md#2026-12-01-v150-release-recipe)).
- Image: `ghcr.io/ursuciprian/ds41-tensorfold:v1.5.1`, digest `sha256:e7e2f5811d5842bcdf83ef76e4a69c4b1a628a11ea9d8a954304c41fc88921a3` (engine commit `fc77907`, tag `v1.5.1`).
- In this release: template-less startup at pinned revision `afc7aa0a` (`load_template=False` in `Dsv41App`, [#25](../../issues/25)), `vision.trim` in `cone._trim` fixing multimodal `image_url` prompts under tapered cone prefill (`TF_DSV41_IMAGES: 'native'` + `TF_DSV41_CONE_TAPER: '1'`, [#26](../../issues/26)), `124` GB10 container pytests + live TP=2 streamed `image_url` verification (`0` errors), and `32/32` bit-exact tokens vs `v1.5.0` (`C8 == C1`). Since v1.5.0: PDL chains across `router_gemv` (`R <= 16`), `mhc_cuda` (`site1`/`site2`), and `draft_head_q4`; compacted `x3ld` active work tiles unlocking `(8, 12)` DSpark widths for `R > 16`; smem-staged split-N `dh_topk_split_kernel` (`3.6–4.4x` faster top-K at `R = 4..24`); `csa2/attn_cuda` `cp8` overlap + direct SWA merge (`!has_comp`, `-2.2` to `-3.2 us/layer`); `TF_DSV41_PF_INDEX_SPLIT: '256'` TP=2 prefill indexer split with tapered-cone compatibility (`+20.5%` at 512, `+5.8%` at 1K, `+5.9%` at 128K); `TF_DSV41_SNAP_ASYNC: '1'` pinned D2H prompt snapshots; persistent concurrent `engram_native` reader threads; `TF_DSV41_SPEC_NUCLEUS: '1'`, `TF_DSV41_DENSE_V3_SK3: 'opt'`, per-tenant cache scope isolation ([#13](../../issues/13)), and post-load workspace reclaim ([#11](../../issues/11)).
- Open items tracked as issues:
  - [#7](../../issues/7) trunk attention / shared-expert requantization exploration
  - [#1](../../issues/1) community results and setup reports
  - Drafter D2 distillation against `EXL3 2.9 bpw` teacher logits on code, prose, and reasoning traces

## Repository

| Path | What |
|---|---|
| [recipes/](recipes/) | the sparkrun recipe |
| [docs/setup.md](docs/setup.md) | download, Engram packing, copy to the worker, drafter D1, headless setup, memory notes |
| [tools/pack_engram.py](tools/pack_engram.py) | packs the Engram tables into per-rank shards, and checks them |
| [gate/](gate/) | quality gate, speed matrix and exactness checks (OpenAI API only) |
| [BENCHMARKS.md](BENCHMARKS.md) | every number, with method and provenance |
| [scripts/make_charts.py](scripts/make_charts.py) | renders the charts from [docs/data/bench.csv](docs/data/bench.csv) |

## Acknowledgments

- The engine is my fork of [TensorFold](https://github.com/ashhart/TensorFold) with Jay Leaton's
  DeepSeek-V4.1-Flash family from
  [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark).
  [tools/pack_engram.py](tools/pack_engram.py) is adapted from his Engram packer, and the image ships his prefill
  tile table unchanged.
- [recipes/seccomp-io-uring.json](recipes/seccomp-io-uring.json) is Docker's default seccomp profile from
  [moby/profiles](https://github.com/moby/profiles) with one rule added.
- The charts use the [Inter](https://github.com/rsms/inter) typeface (SIL OFL 1.1).

## License

Apache-2.0 for this repository ([LICENSE](LICENSE)). The Inter font in docs/fonts is SIL OFL 1.1
([docs/fonts/LICENSE.txt](docs/fonts/LICENSE.txt)). The engine image, the model weights and the drafter overlay have
their own licenses; see [NOTICE](NOTICE). The image is built on NVIDIA's NGC PyTorch container: pulling or running
it means accepting the NVIDIA Software License Agreement and the Product-Specific Terms for NVIDIA AI Products for
the NVIDIA parts (links in NOTICE).
