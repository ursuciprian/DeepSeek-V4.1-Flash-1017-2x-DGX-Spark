# Benchmarks

Every number here comes from my two DGX Sparks. The newest results are first; the older sections follow
unchanged. Chart data for the README: [docs/data/bench.csv](docs/data/bench.csv).

## 2026-12-08: v1.5.1 release recipe

Bug-fix patch over `v1.5.0`: image `ghcr.io/ursuciprian/ds41-tensorfold:v1.5.1` (engine commit `fc77907`, tag `v1.5.1`, digest `sha256:e7e2f5811d5842bcdf83ef76e4a69c4b1a628a11ea9d8a954304c41fc88921a3`). No CUDA kernels or recipe env knobs changed; all `v1.5.0` speed tables carry forward bit-exact.

- **Template-less startup fix ([#25](../../issues/25))**: `Dsv41App.__init__` passes `load_template=False` to `glm5_next.spark.server.App`, so checkpoints at pinned revision `afc7aa0a` (which carry no `chat_template.jinja` and no `chat_template` key in `tokenizer_config.json`) boot cleanly. Verified live on TP=2 against a hardlink view with `chat_template.jinja` removed (`lvv-v2-k6-notmpl`): dropcache boot healthy in **`125 s`** (`96 s` post-launch).
- **Tapered-cone multimodal fix ([#26](../../issues/26))**: Added `vision.trim(win, k)` and invoked it inside `cone._trim` (plus an empty-position guard in `vision.moe`) so `st.image` (`pos`, `vids`, `keep`) shifts and filters in lockstep with tapered decoder rows under the recipe defaults (`TF_DSV41_IMAGES=native` + `TF_DSV41_CONE_TAPER=1`).
  - Container pytest on GB10 (`23/23` prebuilt extensions): **`124 passed, 0 skipped, 0 failed`**, including TP=1 and TP=2 tapered-cone + `bias_vl` multimodal bit-exactness against untapered full mode (`subcone_before`, `subcone_straddle`, `subcone_after`, `long_multi`).
  - Live TP=2 streamed `image_url` verification (`128x128` 4-quadrant RGB PNG, `thinking: disabled`): short sub-cone (`210` prompt tokens), long full-cone with image at start (`4,385` tokens), and long full-cone with image at end (`4,381` tokens) all returned HTTP `200` with accurate 4-quadrant color descriptions (`Red / Green / Blue / Yellow`) and `0` server errors.
- **Thinking switch & exactness**: `{"disabled": 0, "enabled": 58, "default": 58}`, disabled reply `'391'` (`THINKING PASS`); **`32/32 match 1.000`** vs `v1.5.0` serial and **`32/32 match 1.000`** `C8 == C1` (`EXACTNESS PASS`).

## 2026-12-01: v1.5.0 release recipe

What changed against v1.4.0: image `ghcr.io/ursuciprian/ds41-tensorfold:v1.5.0` (engine commit `b377dbb`, tag `v1.5.0`, digest `sha256:3a4aa09d4463059c4894a9217ef521be77aa0efbc2898bd07324b57d8ab8368e`), adding:

- **Programmatic Dependent Launch (PDL) chains & decode kernels**: `router_gemv` PDL tail (`R <= 16` under `PDL=experts`), `mhc_cuda` `site1`/`site2` PDL wait + `finish` `launch_dependents`, `draft_head_q4` PDL across `dh_rot_kernel -> dh_gemv_kernel -> dh_topk_split_kernel` with persistent `xh` and split scratch, `x3ld` compacted active work-tile dispatch unlocking `(8, 12)` DSpark widths for `R > 16` in `routed_fused`, and `csa2/attn_cuda` async `cp8` overlap + direct shared-memory SWA merge (`!has_comp`, `-2.2` to `-3.2 us/layer`) + `topk_cuda` `nvis` bound / `index.scores` `FILL_PAD` skip.
- **Smem-staged split-N `draft_head_q4` top-K (`dh_topk_split_kernel`)**: 1 DRAM read per logit column for `N <= 131,072` (`SLICE_MAX=8192`, `NS <= 16`) with exact tie-breaking (`3.6–4.4x` faster than `dspark.candidates` at `R = 4..24` on GB10).
- **TP=2 replicated indexer split (`TF_DSV41_PF_INDEX_SPLIT: '256'`), async snapshots (`TF_DSV41_SNAP_ASYNC: '1'`), and persistent Engram reader pool**: splits prefill indexer scoring & selection across TP ranks on windows `>= 256` rows (with tapered-cone candidate gather/slice compatibility), performs prompt/DSpark D2H snapshots asynchronously into reusable pinned host buffers, replaces per-call `pthread_create` in `engram_native` with a concurrent persistent thread pool (`PF_MAX_JOBS=8`), and adds opt-in `TF_DSV41_DEPTH_JOINT_RATIO`.

All `sm_121` CUDA kernels compile with `0` stack frame and `0` register spills (`484/484` CPU+GPU pytest cases and `6/6` `TRITON_INTERPRET=1` tests passed; `32/32 match 1.000` exactness vs `v1.4.0` serial and `C8 == C1`).

### Decode (`t/s`)

`ds41-gate/bench.py`, `serve` sampler (`T=1.0, top_p=1.0`) and server-default `base` sampler (`T=1.0, top_p=0.95`), 512 max tokens, median of 2 repeats.

| Workload | C | v1.4.0 `serve` (`tok/s` / TTFT) | v1.5.0 `serve` (`tok/s` / stream / TTFT) | v1.4.0 `base` (`tok/s`) | v1.5.0 `base` `top_p=0.95` (`tok/s` / TTFT) | Change (`serve` / `base` vs v1.4.0) |
|---|--:|--:|--:|--:|--:|---|
| code | 1 | 97.06 (0.42 s) | **97.25** (97.06 / **0.18 s**) | 96.78 | **96.48** (96.29 / 0.18 s) | +0.2% (**-57% TTFT**) / -0.3% |
| code | 4 | 141.30 (0.47 s) | **142.32** (36.55 / 0.49 s) | 141.68 | **143.82** (38.00 / 0.33 s) | **+0.7%** / **+1.5%** |
| code | 8 | 181.69 (0.58 s) | **181.69** (23.39 / **0.48 s**) | 180.34 | **182.35** (23.86 / 0.46 s) | parity / **+1.1%** |
| prose | 1 | 52.37 (0.22 s) | **52.70** (52.59 / **0.18 s**) | 52.02 | **52.09** (51.97 / **0.15 s**) | **+0.6%** / +0.1% |
| prose | 4 | 103.48 (0.32 s) | **103.11** (27.24 / 0.35 s) | 103.49 | **103.75** (27.90 / 0.25 s) | -0.4% / +0.3% |
| prose | 8 | 134.26 (0.35 s) | **136.32** (18.57 / 0.35 s) | 134.66 | **136.36** (18.08 / 0.35 s) | **+1.5%** / **+1.3%** |
| thinking-75 | 1 | 79.33 (0.29 s) | **80.21** (80.04 / 0.33 s) | — | — | **+1.1%** |
| thinking-75 | 4 | 126.00 (0.51 s) | **127.74** (42.24 / 0.48 s) | — | — | **+1.4%** |
| thinking-75 | 8 | 159.21 (0.46 s) | **160.51** (27.32 / 0.46 s) | — | — | **+0.8%** |

### Cold prefill (`PP/s`)

`ds41-gate/bench.py --only-prefill`, median of 3 runs with fresh nonces (no prefix-cache hits).

| Prompt tokens | v1.3.1 `pub131` (`tok/s`) | v1.4.0 (`tok/s` / TTFT) | v1.5.0 (`tok/s`) | v1.5.0 TTFT | Change vs v1.4.0 |
|--:|--:|--:|--:|--:|---|
| 512 | 745.4 | 704.3 (0.73 s) | **848.9** | **0.61 s** | **+20.5%** |
| 1,024 | 1,045.8 | 1,060.0 (0.94 s) | **1,121.7** | **0.89 s** | **+5.8%** |
| 2,048 | 1,343.3 | 1,392.4 (1.48 s) | **1,409.9** | **1.44 s** | **+1.3%** |
| 4,096 | 1,820.1 | **1,826.3** (2.25 s) | 1,676.6 | 2.43 s | -8.2% median (repeat 3: `1,899.2` / `2.16 s`) |
| 16,384 | 2,419.6 | **2,423.4** (6.73 s) | 2,392.5 | 6.85 s | -1.3% (within noise; repeat 3: `2,496.8`) |
| 32,768 | 2,574.0 | 2,555.1 (12.81 s) | **2,582.3** | **12.70 s** | **+1.1%** |
| 131,072 | 2,485.7 | 2,452.3 (53.46 s) | **2,597.7** | **50.46 s** | **+5.9%** (`-3.00 s` TTFT) |

### Calibrated verify curve, `spec_draft` reuse, boot & memory

- **Calibrated verify / DSpark table (`calib-9d3babe06f353d84b7aa.json`)**: `draft 3.01 ms`, `slot 2.48 ms`, raw `verify 1/2/4/6/8/16/24/32 rows`: **`22.0, 26.9, 36.1, 43.2, 50.4, 79.4, 94.9, 114.1 ms`**.
- **Speculative DSpark reuse (`/health` `spec_draft`)**: `serve` matrix (`37,522` completion tokens): **`4,677 / 4,749` used (`98.48%`, `72` dropped)**; `base` matrix (`24,753` completion tokens, `TF_DSV41_SPEC_NUCLEUS: '1'`): **`2,564 / 2,591` used (`98.96%`, `26` dropped)**; cumulative across both suites **`7,241 / 7,340` (`98.65%`)**.
- **Cold boot (`dropcache` on both Sparks, 23/23 CUDA extensions prebuilt)**: `113 s` total (`88 s` post-launch).
- **Post-benchmark `MemAvailable`**: `7.68 GiB` on rank 0 (`dgx-01`), `9.11 GiB` on rank 1 (`dgx-02`).
- **Thinking switch & exactness**: `{"disabled": 0, "enabled": 58, "default": 58}`, disabled reply `'391'` (`THINKING PASS`); `32/32 match 1.000` (`v1.5.0` vs `v1.4.0` serial, and `v1.5.0 C8` vs `C1`).

## 2026-12-01: v1.4.0 release recipe

What changed against v1.3.1: image `ghcr.io/ursuciprian/ds41-tensorfold:v1.4.0` (engine commit `695bc91`, tag `v1.4.0`, digest `sha256:ad868733b22b04f4376d205e384410912ea6fe3ce88b1bd339a651181a0b83b1`), adding:

- **Round glue, speculative DSpark reuse & GPU sampling (`#4`)**: subset-capable `Spec.take` + `Drafter.tree_of` across active-slot transitions (`C8 -> C7`, `FIRST_SERIAL`, suffix `lookup`), `TF_DSV41_SPEC_NUCLEUS: '1'` for default `T=1.0, top_p=0.95` nucleus sampling (`98.99%` speculative hit rate vs `0%` in `v1.3.1`), 2-kernel Triton `keyed_gpu.local_best_dev` with boot pre-warm + pure-keyed TP fast path skipping `cand_gather`/`cand_fetch`/`VS.choose`, stacked row-mode `Drafter.ingest_many` (`1` `RowWin` `kv_store` per block, `main_proj.split = (2, 4)`), event-synchronized `engram_gate`, double-buffered `RowTable`, async pinned `DraftInputs` / `nucleus.Pre`, and `/metrics` + `/health` `spec_draft` counters.
- **`dense3` `SK3='opt'` + single-atomic `lanes_linear2_kernel` & `engram` decode kernels**: `TF_DSV41_DENSE_V3_SK3: 'opt'` (`o: (3, 4), wob: (2, 4)` -> `80` CTAs = **1 single wave on GB10 across both `M <= 16` and `M = 17..32`**), fused single-fence/single-atomic `tile_epilogue` in `lanes_linear2_kernel` (`0` stack frame and `0` spills across all 10 `sm_121` instantiations), `engram.wkv` (`196.6 MB`, L1 & L14) repacked to `dense3` `Lanes`, and `4x` CTA `engram_dec._fuse_dec` (`grid=(R, 4)`) + `PDL`.
- **Per-tenant cache scope isolation (`#13`) & post-load memory reclaim (`#11`)**: opt-in `TF_DSV41_TENANT_HEADER` / `_USER` / `_SALT` / `_REQUIRED` scoping across sessions, disk tier, shared-prefix snapshots, reasoning memory, prompt token memos, and vision caches; post-load `Executor._reclaim` of lazy CUDA graphs + `prefill_mm`/`x3gm`/stage/host workspaces with CUDA workspace credit in `memory.prefill_price`; and HTTP 503 admission-refusal error-body reporting in `gate/fidelity_probe.py` + `gate/gate.py`.

All `sm_121` CUDA kernels compile with `0` stack frame and `0` register spills (`155/155` `v1.4.0` CPU, `TRITON_INTERPRET=1`, calibration-knob, and GB10 GPU bitwise & CUDA Graph tests passed).

### Decode (`t/s`)

`ds41-gate/bench.py`, `serve` sampler (`T=1.0, top_p=1.0`) and server-default `base` sampler (`T=1.0, top_p=0.95`), 512 max tokens, median of 2 repeats. `v1.4.0` ships a single unified recipe (`TF_DSV41_DENSE_V3_SK3: 'opt'`, `TF_DSV41_SPEC_NUCLEUS: '1'`) that beats both `v1.3.1` `pub131` (`SK3: 'all'`) and `v1.3.1` `SK3: '1'` across prose and thinking-75 without splitting the recipe.

| Workload | C | v1.3.1 `pub131` (`SK3=all`) | v1.3.1 (`SK3=1`) | v1.4.0 `serve` (`tok/s` / stream / TTFT) | v1.4.0 `base` `top_p=0.95` (`tok/s` / TTFT) | Change (`serve` vs `pub131`) |
|---|--:|--:|--:|--:|--:|---|
| code | 1 | 99.33 (0.22 s) | 95.92 (0.23 s) | **98.78** warm / 97.06 rc (0.28 s) | **96.78** (0.18 s) | parity (+3.0% vs `SK3=1`) |
| code | 4 | 141.02 (0.48 s) | 139.02 (0.48 s) | **141.30** (36.31 / 0.47 s) | **141.68** (0.33 s) | **+0.2%** (+1.6% vs `SK3=1`) |
| code | 8 | 182.09 (0.48 s) | 179.22 (0.48 s) | **181.69** (23.41 / 0.56 s) | **180.34** (0.46 s) | -0.2% (parity, +1.4% vs `SK3=1`) |
| prose | 1 | 50.71 (0.22 s) | 50.29 (0.25 s) | **52.37** (52.25 / 0.22 s) | **52.02** (0.19 s) | **+3.3%** (+4.1% vs `SK3=1`) |
| prose | 4 | 98.06 (0.41 s) | 99.90 (0.36 s) | **103.48** (27.21 / 0.32 s) | **103.49** (0.25 s) | **+5.5%**, **-22.0% TTFT** |
| prose | 8 | 130.19 (0.36 s) | 130.82 (0.35 s) | **134.26** (18.39 / 0.35 s) | **134.66** (0.35 s) | **+3.1%** (+2.6% vs `SK3=1`) |
| thinking-75 | 1 | 75.05 (0.29 s) | 75.62 (0.31 s) | **79.33** (79.15 / 0.29 s) | — | **+5.7%** (+4.9% vs `SK3=1`) |
| thinking-75 | 4 | 121.13 (0.52 s) | 119.41 (0.52 s) | **126.00** (42.38 / 0.51 s) | — | **+4.0%** (+5.5% vs `SK3=1`) |
| thinking-75 | 8 | 150.24 (0.47 s) | 154.58 (0.46 s) | **159.21** (26.96 / 0.46 s) | — | **+6.0%** (**+3.0%** vs `SK3=1`) |

### Cold prefill (`PP/s`)

`ds41-gate/bench.py --only-prefill`, median of 3 runs with fresh nonces (no prefix-cache hits).

| Prompt tokens | v1.2.4 (`tok/s`) | v1.3.0 (`rc-full`) | v1.3.1 (`pub131`) | v1.4.0 (`tok/s`) | v1.4.0 TTFT | Change vs v1.3.1 / v1.3.0 |
|--:|--:|--:|--:|--:|--:|---|
| 512 | 646.1 | 722.6 | 745.4 | **704.3** | **0.73 s** | +9.0% vs v1.2.4 |
| 1,024 | 780.1 | 933.7 | 1,045.8 | **1,060.0** | **0.94 s** | **+1.4% vs v1.3.1** (+13.5% vs v1.3.0) |
| 2,048 | 1,048.5 | 1,020.1 | 1,343.3 | **1,392.4** | **1.48 s** | **+3.7% vs v1.3.1** (**+36.5%** vs v1.3.0) |
| 4,096 | 1,392.6 | 1,791.2 | 1,820.1 | **1,826.3** | **2.25 s** | **+0.3% vs v1.3.1** (+21.8% above `#9`'s `1,500` target) |
| 16,384 | 2,462.7 | 2,436.0 | 2,419.6 | **2,423.4** | **6.73 s** | +0.2% (parity) |
| 32,768 | 2,591.4 | 2,571.1 | 2,574.0 | **2,555.1** | **12.81 s** | -0.7% (within noise) |
| 131,072 | 2,481.3 | 2,476.2 | 2,485.7 | **2,452.3** | **53.46 s** | -1.3% (within noise) |

### Calibrated verify curve, `spec_draft` reuse, boot & memory

- **Calibrated verify / DSpark table (`calib-879da5ff31ff5a916e6a.json`)**: `draft 3.08 ms`; raw `verify 1/2/4/6/8/16/24/32 rows`: **`21.94, 26.97, 36.17, 43.47, 50.46, 79.45, 96.64, 113.70 ms`** (32-row verify down `-5.30 ms` vs `pub131`'s `119.0 ms` and `-1.40 ms` vs `SK3=1`'s `115.1 ms`).
- **Speculative DSpark reuse (`/health` & `/metrics` `spec_draft` counters)**:
  - `serve` matrix (`T=1.0, top_p=1.0`, `35,148` completion tokens across C1/C4/C8): **`3,723 / 3,777` used (`98.57%` hit rate, `53` dropped)**; draft acceptance `20,483 / 26,950` (`76.00%`, `2.39` total tok/round).
  - `base` matrix (`T=1.0, top_p=0.95`, `TF_DSV41_SPEC_NUCLEUS: '1'`, `24,753` completion tokens across C1/C4/C8): **`2,551 / 2,577` used (`98.99%` hit rate vs `0%` in `v1.3.1`)**; cumulative across both suites **`6,274 / 6,354` (`98.74%`)**.
- **Single-GPU harness round breakdown (`test_dsv41_host_gpu.py`, `slots=4`)**: stacked row-mode `commit` dropped **`0.608 -> 0.133 ms` (`4.57x`)**, `draft.pass` dropped **`1.718 -> 1.140 ms` (`1.51x`)**.
- **Cold boot (`dropcache` on both Sparks, 23/23 CUDA extensions prebuilt)**: `115 s` total (`88 s` from `sparkrun` container launch).
- **Post-benchmark `MemAvailable`**: `7.98 GiB` on rank 0 (`dgx-01`), `9.11 GiB` on rank 1 (`dgx-02`), well above the `5.0 GiB` floor.
- **Thinking switch smoke (`thinkprobe.py`)**: `{"disabled": 0, "enabled": 58, "default": 58}`, disabled reply `'391'` (`THINKING PASS`).

## 2026-12-01: v1.3.1 release recipe

What changed against v1.3.0: image `ghcr.io/ursuciprian/ds41-tensorfold:v1.3.1` (engine commit `f7a7970`, tag `v1.3.1`, digest `sha256:60222e7b2d0670b9646e34900cb321909a1be20220fa88a504bd12c93a0c6c77`), adding sub-cone `CONE_TAPER` for prompts `<= 2,560` tokens (`145 <= n <= 2,560`), indexer short-circuit when `nvis_max <= topk` (`512`), decode `select_cand`/`reindex` bypass below `16,384` visible keys, EXL3 `suh` scale-inversion fix (`w / sg`) in `DraftHead.probe_striped_cuda` (`TF_DSV41_DRAFT_HEAD: 'q4'`, `TF_DSV41_DRAFT_Q4_CUDA: '1'`), `dense3` `lanes`-repacked `Drafter.main_proj` with TP column split (`TF_DSV41_DSPARK_PROJ_SPLIT: '1'` at `R <= 16`), dynamic `TF_DSV41_EXPERT_LOADS_DRAFT: '1'` (`R <= 16`), 3-stage `x3ld` `PDL=experts` (`R <= 16`), early `mhc_cuda` `launch_dependents` (`TF_DSV41_MHC_PDL: '1'`), SWA-only `attn_cuda` `ncomp=0` (`5x` fewer CTAs on `L0, L1, mtp.0..2`), `TF_DSV41_DENSE_V3_SK3: 'all'`, and `TF_DSV41_GRAPH_WARM_BUCKETS: '1,2'`. All `sm_121` CUDA kernels compile with `0` stack frame and `0` register spills (`498/498` CPU, interpreter, and GB10 GPU bitwise & CUDA Graph tests passed).

### Cold prefill (`PP/s`)

`ds41-gate/bench.py --only-prefill`, median of 3 runs per boot across `pub131` (published `v1.3.1` image) and `v131-q4-clean` with fresh nonces (no prefix-cache hits).

| Prompt tokens | v1.2.4 (`tok/s` / TTFT) | v1.3.0 (`v130-clean` / `rc-full`) | v1.3.1 (`pub131` / `v131-q4-clean`) | v1.3.1 TTFT | Change vs v1.3.0 (`rc-full`) |
|--:|--:|--:|--:|--:|---|
| 512 | 646.1 (0.78 s) | 718.4 / 722.6 | **745.4 / 735.8** | **0.67 s** | **+3.2%** (+15.4% vs v1.2.4) |
| 1,024 | 780.1 (1.32 s) | 932.6 / 933.7 | **1,045.8 / 1,065.0** | **0.96 / 0.94 s** | **+12.0% to +14.1%** (+36.5% vs v1.2.4) |
| 2,048 | 1,048.5 (1.95 s) | 1,026.6 / 1,020.1 | **1,343.3 / 1,347.4** | **1.54 s** | **+31.7% to +32.1%** (-0.46 s TTFT) |
| 4,096 | 1,392.6 (2.95 s) | 1,794.4 / 1,791.2 | **1,820.1 / 1,819.6** | **2.26 s** | **+1.6%** (+30.7% vs v1.2.4, +51.1% vs v1.2.3) |
| 16,384 | 2,462.7 (6.66 s) | 2,423.5 / 2,436.0 | **2,419.6 / 2,411.1** | **6.77 s** | -0.7% (within noise) |
| 32,768 | 2,591.4 (12.64 s) | 2,576.2 / 2,571.1 | **2,574.0 / 2,567.0** | **12.74 s** | +0.1% (parity) |
| 131,072 | 2,481.3 (52.82 s) | 2,473.7 / 2,476.2 | **2,485.7 / 2,475.8** | **52.74 s** | +0.4% (parity) |

### Decode (`t/s`)

`ds41-gate/bench.py`, `serve` sampler (`T=1.0, top_p=1.0`), 512 max tokens, median of 2 repeats. `pub131` runs the shipped recipe (`TF_DSV41_DENSE_V3_SK3: 'all'`); `v131-rc` is the same engine with `TF_DSV41_DENSE_V3_SK3: '1'` (keep `wo_b` unsplit when prioritizing `thinking-75` C8).

| Workload | C | v1.3.0 (`rc-full` / `v130-clean`) | v1.3.1 `pub131` (`tok/s` / per-stream / TTFT) | v1.3.1 `SK3=1` (`v131-rc`) | Notes |
|---|--:|--:|--:|--:|---|
| code | 1 | 95.09 / 96.45 (0.24 s) | **99.33** (99.13 / 0.22 s) | 95.92 (0.23 s) | **+3.0% to +4.5%**, -8.3% TTFT |
| code | 4 | 141.97 / 142.56 (0.47 s) | 141.02 (36.80 / 0.48 s) | 139.02 (0.48 s) | -0.7% (parity) |
| code | 8 | 182.17 / 183.87 (0.49 s) | **182.09** (23.92 / 0.48 s) | 179.22 (0.48 s) | parity vs `rc-full` |
| prose | 1 | 51.06 / 51.06 (0.22 s) | 50.71 (50.60 / 0.22 s) | 50.29 (0.25 s) | -0.7% (`51.64` on `full` head) |
| prose | 4 | 98.41 / 100.86 (0.36 s) | 98.06 (25.68 / 0.41 s) | **99.90** (0.36 s) | `100.69` on `v131-q4` |
| prose | 8 | 128.83 / 132.87 (0.36 s) | **130.19** (17.31 / 0.36 s) | **130.82** (0.35 s) | +1.1% vs `rc-full` (`132.88` on `v131-q4`) |
| thinking-75 | 1 | 75.88 / 75.88 (0.30 s) | 75.05 (74.90 / 0.29 s) | 75.62 (0.31 s) | -1.1% (within noise) |
| thinking-75 | 4 | 119.50 / 120.68 (0.53 s) | **121.13** (41.80 / 0.52 s) | 119.41 (0.52 s) | **+0.4% to +1.4%** |
| thinking-75 | 8 | 155.84 / 155.96 (0.48 s) | 150.24 (27.09 / 0.47 s) | **154.58** (0.46 s) | set `TF_DSV41_DENSE_V3_SK3: '1'` for C8 thinking |

### Boot, calibration, draft acceptance & memory

- Cold boot (`dropcache` on both Sparks, 23/23 CUDA extensions prebuilt in `/opt/tf-cache`, 10 trunk graphs + 4 DSpark graphs captured at boot): `111 s` total (`100.9 s` engine load).
- Calibrated DSpark costs (`pub131`): `draft 3.07 ms` (down from `3.38 ms` in `v1.3.0`, `-9.2%`), `slot 1.16 ms` (`2.5x` faster commit ingest), `verify 1/2/4/6/8/16/24/32 rows`: `22.0, 27.1, 36.0, 43.1, 50.8, 79.2, 97.7, 119.0 ms` (`115.1 ms` at 32 rows under `SK3=1`).
- Draft acceptance (`bench.py` decode matrix, `34,963` generated tokens): `TF_DSV41_DRAFT_HEAD: 'q4'` kept `19,888 / 25,695` drafted tokens (`77.40%`, `2.71` tokens/spec round), matching `full` (`19,944 / 25,911 = 76.97%`, `2.71` tokens/spec round) after fixing `w / sg` scale inversion.
- `Drafter.main_proj` GB10 microbenchmark (`dense3` `Lanes` + `cols_part` `15,360 -> 2,560` vs full `5,120`): `R=1` `0.234 -> 0.072 ms` (`3.25x`), `R=4` `0.250 -> 0.073 ms` (`3.42x`), `R=16` `0.270 -> 0.089 ms` (`3.03x`), `R=32` `0.425 -> 0.181 ms` (`2.35x`).
- Post-benchmark `MemAvailable`: `7.95 GiB` on rank 0, `8.76 GiB` on rank 1 (above the `5.0 GiB` floor).
- Thinking switch smoke: `{"disabled": 0, "enabled": 58, "default": 58}`, disabled reply `'391'` (`THINKING PASS`).

## 2026-12-01: v1.3.0 release recipe

What changed against v1.2.4: image `ghcr.io/ursuciprian/ds41-tensorfold:v1.3.0` (engine commit `9ff1e0e`, tag `v1.3.0`, digest `sha256:d4b7646d564a849afff102c754f915c060f55ed19787655f0699f4a67abc0a44`), adding multi-tier `pfdense` (`BM=32/64` + single-crossing PDL below 256 rows), `x3gm` `BM=16` `(6,5)` low-row tiles, `TF_DSV41_PF_SHARED_SIDE: '256'`, bit-exact `lanes`-repacked target `lm_head` on `dense3` `WIDE=1`, `TF_DSV41_DRAFT_ROWS_ADAPT: '1'`, DSpark `mhc_cuda` (`R <= 12`), coherent `pdl_wait()` ordering in `x3ld` / `mhc_cuda`, and non-splitting in-piece prompt snapshots (`TF_DSV41_SNAP_IN_PIECE: '1'`, `TF_DSV41_PREFETCH_PREFIX: '1'`). All changed `sm_121` CUDA kernels compile with `0` stack frame and `0` register spills (`308/308` GPU bitwise & CUDA Graph tests passed).

### Cold prefill (`PP/s`)

`ds41-gate/bench.py --only-prefill`, median of 2 runs per boot across two clean boots (`v130-clean` and `rc-full`) with fresh nonces (no prefix-cache hits).

| Prompt tokens | v1.2.3 (`tok/s`) | v1.2.4 (`tok/s` / TTFT) | v1.3.0 (`v130-clean` / `rc-full`) | v1.3.0 TTFT | Change vs v1.2.4 |
|--:|--:|--:|--:|--:|--:|
| 512 | — | 646.1 (0.78 s) | 718.4 / 722.6 | 0.69 s | +11.2% to +11.8% |
| 1,024 | — | 780.1 (1.32 s) | 932.6 / 933.7 | 1.09 s | +19.5% to +19.7% |
| 2,048 | — | 1,048.5 (1.95 s) | 1,026.6 / 1,020.1 | 2.00 s | -2.1% (within noise) |
| 4,096 | 1,204.4 | 1,392.6 (2.95 s) | 1,794.4 / 1,791.2 | 2.27 s | +28.9% (+49.0% vs v1.2.3) |
| 16,384 | — | 2,462.7 (6.66 s) | 2,423.5 / 2,436.0 | 6.73 s | -1.1% |
| 32,768 | 2,037.6 | 2,591.4 (12.64 s) | 2,576.2 / 2,571.1 | 12.71 s | -0.6% (+26.4% vs v1.2.3) |
| 131,072 | 2,138.9 | 2,481.3 (52.82 s) | 2,473.7 / 2,476.2 | 52.91 s | -0.2% (+15.8% vs v1.2.3) |

### Decode (`t/s`)

`ds41-gate/bench.py`, `serve` sampler (`T=1.0, top_p=1.0`), 512 max tokens, median of 2 repeats (`TF_DSV41_DRAFT_ROWS_ADAPT=1`).

| Workload | C | v1.2.3 (`tok/s`) | v1.2.4 (`tok/s` / TTFT) | v1.3.0 (`tok/s` / per-stream / TTFT) | Change vs v1.2.4 |
|---|--:|--:|--:|--:|---|
| code | 1 | 94.55 | 96.92 (0.24 s) | 96.45 (96.27 / 0.24 s) | -0.5% (parity) |
| code | 4 | 138.08 | 144.62 (0.56 s) | 142.56 (37.30 / 0.49 s) | -1.4% tok/s, -12.5% TTFT |
| code | 8 | 172.83 | 184.04 (0.62 s) | 183.87 (24.13 / 0.50 s) | -0.1% tok/s, -19.4% TTFT |
| prose | 1 | 50.31 | 51.45 (0.23 s) | 51.06 (50.91 / 0.22 s) | -0.8% (parity) |
| prose | 4 | 97.46 | 98.14 (0.39 s) | 100.86 (27.53 / 0.35 s) | +2.8% tok/s, -10.3% TTFT |
| prose | 8 | 126.33 | 131.90 (0.43 s) | 132.87 (17.70 / 0.36 s) | +0.7% tok/s, -16.3% TTFT |
| thinking-75 | 1 | 76.01 | 76.89 (0.39 s) | 75.88 (75.69 / 0.30 s) | -1.3% tok/s, -23.1% TTFT |
| thinking-75 | 4 | — | 119.54 (0.62 s) | 120.68 (41.07 / 0.53 s) | +1.0% tok/s, -14.5% TTFT |
| thinking-75 | 8 | 142.49 | 157.54 (0.71 s) | 155.96 (27.70 / 0.48 s) | -1.0% tok/s, -32.4% TTFT |

### Boot, memory & in-piece prompt snapshots

- Cold boot (`dropcache` on both Sparks, 23/23 CUDA extensions prebuilt in `/opt/tf-cache/cuda`): `110 s` (`111 s` / `110 s` across two release-candidate boots; `2.83x` faster than `v1.2.3`'s `311 s`).
- Post-benchmark `MemAvailable`: `8.84 GiB` on rank 0, `10.13 GiB` on rank 1 (above the `5.0 GiB` floor).
- Thinking switch smoke (`thinkprobe.py`): `{"disabled": 0, "enabled": 57, "default": 57}`, disabled reply `'391'` (`THINKING PASS`).
- In-piece prompt snapshot (`TF_DSV41_SNAP_IN_PIECE=1`): non-16-aligned Turn 1 prompt (`1,247` tokens, `mod 16 == 15`, `3.85 s`) replayed with `+3` tail tokens (`1,250` tokens) hit `1,232` cached tokens in `0.82 s` (`4.7x` faster without splitting Turn 1 into a second cone flush); Turn 2 (`1,390` tokens) hit `1,374` cached tokens (`+127` assistant reply tokens via `TF_DSV41_FAST_TURN_SNAP=1`).

### Layer-3 / head GB10 kernel microbenchmarks (`dgx-01`, real `1017` weights)

- Target `lm_head` (`dense3` `lanes` + `WIDE=1`, `0 B` extra RAM, bit-exact vs `dense3` `suh`): `M=20` `1.678 -> 1.168 ms` (`1.44x`), `M=32` `1.786 -> 1.189 ms` (`1.50x`).
- `pfdense` multi-tier (`BM=32/64` at `m <= 128` + single-crossing PDL capped at `m <= 256`): `wo_b` `M=16..128` `1.56x / 1.45x / 1.35x / 1.20x`; `engram` `M=64..128` `1.87x / 1.54x`.
- `x3gm` `BM=16` `(6,5)` (`rows <= 160` in `/opt/tf-cache/gm-tune-1017.json`): `R=32` `3.901 -> 3.735 ms` (`1.04x`), `R=128` `6.473 -> 6.285 ms` (`1.03x`).
- DSpark `mhc_cuda` (`R <= 12` out-of-place): `R=1..4` `33.3 -> 12.7–19.9 us` (`1.67x–2.62x`); lowered calibrated DSpark pass cost `3.446 -> 3.380 ms`.
- Opt-in DSpark `draft_head_q4` CUDA (`TF_DSV41_DRAFT_HEAD=q4` / `trim:32768`, `TF_DSV41_DRAFT_Q4_CUDA=1`, shipped off by default): `M=5` `1.215 -> 0.791 ms` (`1.54x`), `M=20` `1.870 -> 0.821 ms` (`2.28x`), `M=40` `2.716 -> 1.173 ms` (`2.32x`); `trim:32768` `0.440–0.617 ms` (`2.76x–4.40x`).

## 2026-11-30: v1.2.4 release recipe

What changed against v1.2.3: image `ghcr.io/ursuciprian/ds41-tensorfold:v1.2.4` (engine commit `20b5899`, tag `v1.2.4`, digest `sha256:1923f1c66e662f40e2f5845ee4ef1a23f4e0ed19b9c406e646e373093ea32459`), combining CUDA kernel and prefill improvements across `x3gm`, `dense3` + `PDL`, `mhc_cuda`, `x3ld`, `xgroup`, tapered cone prefill, parallel weight loading, and fast-prefill turn-end session snapshots.

### Cold prefill (`PP/s`)

`ds41-gate/bench.py --only-prefill`, median of 2 runs with fresh nonces (no prefix-cache hits).

| Prompt tokens | v1.2.3 (`tok/s`) | v1.2.4 (`tok/s`) | v1.2.4 TTFT | Change |
|--:|--:|--:|--:|--:|
| 4,096 | 1,204.4 | 1,392.6 | 2.95 s | +15.6% |
| 16,384 | — | 2,462.7 | 6.66 s | — |
| 32,768 | 2,037.6 | 2,591.4 | 12.64 s | +27.2% (-3.44 s) |
| 131,072 | 2,138.9 | 2,481.3 | 52.82 s | +16.0% (-8.46 s) |

### Decode (`t/s`)

`ds41-gate/bench.py`, `serve` sampler (`T=1.0, top_p=1.0`), 512 max tokens, median of 2 repeats against `pub123`.

| Workload | C | v1.2.3 (`tok/s`) | v1.2.4 (`tok/s`) | v1.2.4 per-stream | v1.2.4 TTFT | Change |
|---|--:|--:|--:|--:|--:|--:|
| code | 1 | 94.55 | 96.92 | 96.73 | 0.24 s | +2.5% |
| code | 8 | 172.83 | 184.04 | 24.39 | 0.62 s | +6.5% |
| prose | 1 | 50.31 | 51.45 | 51.31 | 0.23 s | +2.3% |
| prose | 8 | 126.33 | 131.90 | 17.48 | 0.43 s | +4.4% |
| thinking-75 | 1 | 76.01 | 76.89 | 76.68 | 0.39 s | +1.2% |
| thinking-75 | 8 | 142.49 | 157.54 | 28.00 | 0.71 s | +10.6% (+14.3%/stream) |

### Boot & multi-turn session reuse

- Cold boot (`dropcache` on both Sparks): `311 s -> 113 s` (`2.75x` faster).
- Thinking switch smoke (`thinkprobe.py`): `{"disabled": 0, "enabled": 57, "default": 57}`, disabled reply `'391'` (`THINKING PASS`).
- Multi-turn `TF_DSV41_FAST_TURN_SNAP=1`: Turn 1 (`2,622` prompt + `192` generated tokens, `4.74 s`) followed by Turn 2 (`2,829` prompt tokens + `64` generated tokens) hit `2,813` cached tokens (`+191` assistant reply tokens cached in RAM; `1.09 s` total wall).

### Layer-3 GB10 kernel microbenchmarks (`dgx-01`, real `1017` weights)

- `wo_a` (`dense3`, 10.49 MB, `SK3=1` + `PDL=seg,single` + `WIDE=1` vs `v1.2.3` `SK=8, PDL=0`): `R=1` cold `60.1 -> 31.1 us` (`1.93x`), `R=4` cold `57.4 -> 33.8 us` (`1.70x`), `R=16` cold `68.6 -> 43.2 us` (`1.59x`), `R=24` warm `49.1 -> 32.9 us` (`1.49x`), `R=32` warm `55.3 -> 36.6 us` (`1.51x`).
- `mhc_cuda` (`MR=32` + `FIN_CTAS=16`, 83 boundaries/window, bitwise equal to Triton): `R=20` `45.4 -> 24.8 us` (`1.83x`, `-1.71 ms`/window), `R=24` `46.2 -> 28.4 us` (`1.63x`, `-1.48 ms`/window), `R=32` `47.1 -> 30.9 us` (`1.52x`, `-1.34 ms`/window).
- `x3gm` prefill MoE (`128B` `LDGSTS` alignment + `GM_DN1` + CUDA `plan` vs `v1.2.3`): `R=512` `12.85 -> 10.00 ms` (`1.29x`), `R=1024` `15.09 -> 11.89 ms` (`1.27x`), `R=2048` `18.88 -> 15.61 ms` (`1.21x`), `R=2544` `32.34 -> 25.59 ms` (`1.26x`), `R=4096` `37.10 -> 30.70 ms` (`1.21x`).
- `x3ld` fused decode MoE (`TF_DSV41_X3LD_FUSED=1`): `-12.3 us`/layer cold at `R=1` up to `-106.8 us`/layer cold at `R=24`.

## 2026-11-15: v1.2.3 release recipe

What changed against v1.2.2: one recipe line, `TF_DSV41_X3LD_MTILE_FAST: '1'`, and the image
`ghcr.io/ursuciprian/ds41-tensorfold:v1.2.3` (engine commit `1e23063`, from `bd99990`). The image adds two decode
options, both off unless set: `TF_DSV41_X3LD_MTILE_FAST`, which the recipe now sets, and `TF_DSV41_ROUTER_TILE4`, which
did not pass my kernel step and stays off. Drafter D1, the weights and every other setting are the same.

Why: above 16 rows the routed-expert decode kernel (x3ld) splits an expert's rows into two member tiles of 16, and
the shared expert always has more than 16 rows in such a window. The member tile was the slowest index of the launch
grid, so the second tile read the same weights a whole slab of work later. With the knob the grid is
`blockIdx.x = u * MT + tile`, `blockIdx.z = mat * SK + split`: the two tiles of a work item are adjacent programs and
the second read can hit L2. Each work item keeps its code, K range and output rows, so the output is the same bits.
On a real layer at 24 rows the kernel step saved 55.5 to 60.7 us a layer, every cell bitwise equal to the old order.

Setup: I wrote the keep rule before the first boot (6 numbered lines: exactness, gate, no worse cell, a decode cell
better beyond noise, memory, guards) and checked every line with a script. Alternating boots on 2026-11-15, A = v1.2.2
settings, B = A + `TF_DSV41_X3LD_MTILE_FAST: '1'`, in the order A B B A, all four on the image built from `1e23063` (ds41-tf:dec3b; the v1.2.3 image is that build with labels added). Every boot ran
the decode bench, prefill on real text, the agentic buckets and eight 124K-token prompts at once; the first B boot also
ran exactness, the 27 greedy C1 replies, the full gate and two more fidelity runs at 241,157 tokens. Before the boots
the image's engine files matched commit `1e23063`, its tests for the changed code passed (90 on the GPU and host, 23
more under the Triton interpreter), and two mutants of the new launch order (tile and work item decoded swapped; the
grid without the member tiles) failed the bit-for-bit GPU test as required. All six lines passed.

First run. The same A/B with the same image ran on 2026-11-13 under a rule written before it, and missed one line:
short-prompt time to first token on `/v1/completions` on the first B boot, 0.199 s against 0.196 and 0.198 s on the A
boots, was called worse (+1.02% at a noise floor of 1.02%). The second B boot had 0.196 s on the same cell. The knob
only changes windows above 16 rows and a single short completion has none, but the rule stood and nothing shipped.
This run on 2026-11-15 is the one confirmatory rerun, with the rule text unchanged; I set before it that there would
be no further rerun whatever the result. On the first run the decode cells moved the same way (code C8 +2.3%,
thinking-75 C8 +1.8%, code C4 +0.9%, mean of 2 boots) and every other line passed.

### Decode

Aggregate tok/s, 512 tokens, 8 short prompts per workload, median of 2 runs per boot.

| Workload | Sampler | C | v1.2.2, A1 / A2 | v1.2.3, B1 / B2 | v1.2.2, mean | v1.2.3, mean | Change |
|---|---|--:|--:|--:|--:|--:|--:|
| code | serve | 1 | 94.20 / 94.88 | 95.11 / 94.68 | 94.54 | 94.90 | +0.38% |
| code | serve | 4 | 136.02 / 136.53 | 138.73 / 137.43 | 136.28 | 138.08 | +1.32% |
| code | serve | 8 | 167.86 / 170.15 | 173.35 / 171.83 | 169.00 | 172.59 | +2.12% |
| code | greedy | 1 | 92.00 / 92.69 | 92.87 / 92.87 | 92.34 | 92.87 | +0.57% |
| prose | serve | 1 | 50.06 / 50.25 | 50.31 / 50.32 | 50.16 | 50.31 | +0.32% |
| prose | serve | 4 | 97.08 / 95.80 | 97.30 / 97.62 | 96.44 | 97.46 | +1.06% |
| prose | serve | 8 | 124.95 / 122.16 | 127.20 / 126.25 | 123.56 | 126.72 | +2.57% |
| prose | greedy | 1 | 53.49 / 53.82 | 53.84 / 53.93 | 53.66 | 53.89 | +0.43% |
| thinking-75 | serve | 1 | 75.71 / 75.33 | 76.16 / 75.65 | 75.52 | 75.91 | +0.51% |
| thinking-75 | serve | 4 | 119.71 / 119.24 | 120.85 / 119.32 | 119.47 | 120.08 | +0.51% |
| thinking-75 | serve | 8 | 138.90 / 140.63 | 143.44 / 142.86 | 139.76 | 143.15 | +2.42% |
| thinking-75 | greedy | 1 | 79.47 / 80.30 | 80.11 / 79.80 | 79.88 | 79.95 | +0.09% |

The comparison script called four cells better beyond noise (code serve C4 and C8, prose serve C8, thinking-75 serve
C8) and none worse. The gain sits where the knob acts: windows above 16 rows, which C8 (and code C4) reach with
drafts. Serve = card sampler (T=1.0, top_p 1.0), greedy = T=0.

### Agentic C8

Same prompt set and method as the v1.2.2 section. Pair 1 = boots A1 and B1, pair 2 = B2 and A2.

| Bucket | Pair | Wall A → B | Change | Median TTFT A → B |
|---|--:|--:|--:|--:|
| a8k | 1 | 163.6 → 149.2 s | -8.8% | 23.26 → 17.26 s |
| a8k | 2 | 151.0 → 151.4 s | +0.3% | 17.54 → 20.09 s |
| a16k | 1 | 208.4 → 191.1 s | -8.3% | 29.96 → 22.18 s |
| a16k | 2 | 189.8 → 188.7 s | -0.6% | 23.67 → 25.32 s |
| a32k | 1 | 479.3 → 441.8 s | -7.8% | 69.72 → 61.33 s |
| a32k | 2 | 445.9 → 415.1 s | -6.9% | 62.57 → 59.37 s |

Replies text-identical between A and B on all 24 requests of every bucket in both pairs (144 of 144). No bucket's wall
or median TTFT was worse beyond noise. The 32K bucket was faster in both pairs (mean -7.38% against a noise band of
7.22%), but A1 was slower than the other three boots on every bucket, on 8K and 16K A2 matches B, and my rule only
tests for worse, so I do not claim an agentic gain.

### Eight 124K-token prompts at once

Same prompts and method as the v1.2.2 section.

| | A1 | B1 | B2 | A2 |
|---|--:|--:|--:|--:|
| Answered | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| Wall | 474 s | 470 s | 468 s | 467 s |
| Lowest MemAvailable over the boot, rank 0 / rank 1 | 7.1 / 8.3 GiB | 7.0 / 8.4 GiB | 7.4 / 8.5 GiB | 7.4 / 8.5 GiB |

No out-of-memory line and no admission refusal on any boot. MemAvailable sampled every 20 s over the whole boot.

### Prefill on real text and short-prompt TTFT

3 prompts per length per boot, fresh nonce per prompt, median of 3 per boot.

| Cell | A1 | B1 | B2 | A2 |
|---|--:|--:|--:|--:|
| 4K prefill, tok/s | 1,126.7 | 1,111.1 | 1,172.4 | 1,219.2 |
| 32K prefill, tok/s | 2,031.8 | 2,045.7 | 2,046.4 | 2,041.8 |
| 128K prefill, tok/s | 2,077.8 | 2,120.6 | 2,145.2 | 2,143.9 |
| TTFT chat, s | 0.303 | 0.299 | 0.300 | 0.313 |
| TTFT completions, s | 0.197 | 0.197 | 0.197 | 0.197 |

No cell worse beyond noise. Over all six requests per arm the median was 2,036.3 against 2,046.1 tok/s at 32K and
2,108.7 against 2,121.0 at 128K (ratio 1.005 and 1.006); I do not claim a prefill change.

### Gate

Full release gate on 2026-11-15, on the first B boot: this recipe with only the four host paths and the local image tag
changed (106 of 106 env keys present with the recipe's values on both ranks), the v1.2.3 build (engine `1e23063`),
drafter D1, card sampler (T=1.0, top_p 1.0, top_k 0) on every request. All lanes passed: reasoning, tool_turn,
tool_only_turn, tc45 (3 of 3), hardmode 93 (bar 88), fidelity 20 of 20 at each of six depths (15,940 to 247,292
tokens), prefix 16 of 16, long_session, long_decode, corruption 0. Exactness: token IDs identical to the 2026-10-19
recipe in 32 of 32 sequences at C1 and 32 of 32 at C8. 27 greedy C1 replies text-identical to the v1.0.1 image. Two
more fidelity runs on the same boot after the gate, at 16,072 and 241,157 tokens: 20 of 20 at both depths in both runs.
No admission refusal on that boot. Lowest MemAvailable over the boot, the extra runs and the eight 124K-token prompts
included: 7.0 GiB on rank 0, 8.4 GiB on rank 1. The boot was healthy 296 s after start.

Engine test suite of the v1.2.2 release (same 30 files, same command) on the `1e23063` build on 2026-11-16: 407
passed, 19 skipped, 1 failed. The failure, `test_spec_drafted_equals_serial_gpu[4]` in `tests/cuda/test_dsv41_host_gpu.py`,
fails with the same assertion on the v1.2.2 image and was the one failure of the v1.2.2 run as well.

Not run on this image before release: the top-level thinking switch smoke (the request code is the same as in v1.2.2).

## 2026-11-09: v1.2.2 release recipe

What changed against v1.2.1: one recipe line, `NCCL_MAX_CTAS: '4'`, and the image
`ghcr.io/ursuciprian/ds41-tensorfold:v1.2.2` (engine commit `bd99990`, from `e5574f9`). The image adds prefill
logging (`[dsv41 pfrows]`, and `TF_DSV41_MEMPROBE_LOW`, off unless set) and honours a top-level
`"thinking": {"type": "disabled" | "enabled"}` field. Drafter D1, the weights and every other setting are the same.

Why: NCCL's first exchange maps 128 x 9,416 KiB of pinned host memory per rank (1,225 MiB). I measured that with no
model on both ranks, and the engine's memory map holds the same 128 mappings. With `NCCL_MAX_CTAS=4` NCCL maps
122 MiB. No-model all-gathers of 1, 4, 16, 64 and 256 MiB took 0.15, 0.37, 1.24, 5.06 and 17.73 ms with 4 CTAs
against 0.43-0.93, 0.51-1.08, 1.19-1.68, 5.43-5.44 and 18.2-19.2 ms without (one run each). The engine fills a
prompt in 2,048-row pieces when free memory allows and in 1,024-row pieces otherwise, and the freed 1.1 GiB is enough
for 2,048 rows.

Setup: I wrote the keep rule before the first boot (7 numbered lines: exactness, gate, no worse cell, every 32K and
128K prompt at 2,048 rows, agentic, memory, guards) and checked every line with a script. All seven passed.
Alternating boots on 2026-11-09, A = v1.2.1 settings, B = A + `NCCL_MAX_CTAS: '4'`, in the order A B B A. All four boots
ran one image, v1.2.1's engine plus the logging, with `TF_DSV41_MEMPROBE_LOW=30` in both arms, so the NCCL line was the
only difference. Every boot ran the decode bench, prefill on real text, the agentic buckets and eight 124K-token
prompts at once; the first B boot also ran exactness, the 27 greedy C1 replies, the full gate and two more fidelity
runs at 241,157 tokens. Before the boots, the image's tests passed (126), three mutants of the logging code failed
their tests as required, and the probe cost 0.1 us on a decode round it skips.

### Agentic C8

Same prompt set and method as the v1.2.0 section. Pair 1 = boots A1 and B1, pair 2 = B2 and A2.

| Bucket | Prompt tokens | Pair | Wall A → B | Change | Median TTFT A → B | Prompt tok/s A → B |
|---|--:|--:|--:|--:|--:|--:|
| a8k | 7,958 to 8,579 | 1 | 186.3 → 151.3 s | -18.8% | 33.6 → 19.1 s | 1,059 → 1,303 |
| a8k | | 2 | 186.0 → 145.6 s | -21.7% | 28.0 → 16.8 s | 1,060 → 1,354 |
| a16k | 15,510 to 17,065 | 1 | 255.5 → 188.8 s | -26.1% | 41.8 → 24.0 s | 1,525 → 2,064 |
| a16k | | 2 | 252.9 → 187.7 s | -25.8% | 51.7 → 22.0 s | 1,541 → 2,076 |
| a32k | 28,820 to 33,108 | 1 | 535.8 → 411.7 s | -23.2% | 118.5 → 53.1 s | 1,363 → 1,773 |
| a32k | | 2 | 522.9 → 419.9 s | -19.7% | 102.2 → 59.2 s | 1,396 → 1,739 |

Replies text-identical between A and B on all 24 requests of every bucket in both pairs (144 of 144). Noise on the
mean of the two boots, from the spread inside an arm: wall 1.0% to 3.1%, median TTFT 15% to 21%; every bucket's
wall and TTFT change is larger.

### Eight 124K-token prompts at once

Eight real-text prompts of about 124K tokens (the 128K prefill prompts cut to 95% so that eight fit the
1,048,576-token pool), each behind a fresh nonce, sent together, up to 1,024 new tokens, T=0.

| | A1 | B1 | B2 | A2 |
|---|--:|--:|--:|--:|
| Answered | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| Wall | 642 s | 467 s | 465 s | 695 s |
| Lowest MemAvailable, rank 0 / rank 1 | 6.28 / 7.18 GiB | 7.15 / 8.41 GiB | 7.30 / 8.46 GiB | 5.96 / 7.21 GiB |

No out-of-memory line and no admission refusal on any boot. The probe's lowest free memory at a round's peak over each
whole B boot was 5.67 and 5.66 GiB on rank 0 and 6.42 and 6.83 GiB on rank 1 (the rule asked for 4.0).

### Prefill on real text and short-prompt TTFT

3 prompts per length per boot, fresh nonce per prompt. Per request, with the smallest piece size the prompt ran at:

| Boot | 32K, tok/s (rows) | 128K, tok/s (rows) |
|---|---|---|
| A1 | 1,793.9 (2,048), 1,792.5 (1,024), 1,602.9 (1,024) | 1,717.6 (1,024), 1,806.2 (1,024), 1,792.8 (1,024) |
| B1 | 2,058.9, 2,008.0, 2,000.2 (all 2,048) | 2,083.6, 2,132.7, 2,151.6 (all 2,048) |
| B2 | 2,065.6, 2,001.8, 2,063.9 (all 2,048) | 2,090.4, 2,100.6, 2,147.7 (all 2,048) |
| A2 | 2,067.2, 1,848.7, 2,059.1 (all 2,048) | 2,015.1, 2,109.1, 2,116.4 (all 2,048) |

| Cell, median of 3 | A1 / A2 | B1 | B2 | Noise | Call |
|---|--:|--:|--:|--:|---|
| 4K prefill, tok/s | 819.9 / 853.6 | 1,116.1 | 1,090.6 | 4.03% | better |
| 32K prefill, tok/s | 1,792.5 / 2,059.1 | 2,008.0 | 2,063.9 | 13.84% | noise |
| 128K prefill, tok/s | 1,792.8 / 2,109.1 | 2,132.7 | 2,100.6 | 16.21% | noise |
| TTFT chat, s | 0.368 / 0.335 | 0.303 | 0.307 | 9.39% | better |
| TTFT completions, s | 0.223 / 0.202 | 0.193 | 0.194 | 9.88% | noise |

The 32K and 128K medians fall inside the A-to-A spread, because A2 ran at 2,048 rows throughout. The 4K cell moves a
lot inside one boot (662 to 1,258 tok/s on A2), and 4K on these boots was lower than on the v1.2.0 retest, so I do
not claim a 4K gain.

### Decode

Aggregate tok/s, 512 tokens, 8 short prompts per workload, median of 2 runs per boot, pooled per arm, as in the
v1.2.0 section.

| Workload | Sampler | C | v1.2.1 | v1.2.2 | Change | Noise |
|---|---|--:|--:|--:|--:|--:|
| code | serve | 1 | 91.82 | 98.00 | +6.72% | 10.69% |
| code | serve | 4 | 122.47 | 141.09 | +15.21% | 23.88% |
| code | serve | 8 | 168.59 | 175.06 | +3.84% | 4.13% |
| code | greedy | 1 | 95.08 | 95.70 | +0.65% | 1.10% |
| prose | serve | 1 | 50.91 | 51.68 | +1.51% | 1.93% |
| prose | serve | 4 | 97.02 | 100.75 | +3.84% | 4.16% |
| prose | serve | 8 | 127.89 | 130.28 | +1.86% | 1.01% |
| prose | greedy | 1 | 54.34 | 55.23 | +1.65% | 1.00% |
| thinking-75 | serve | 1 | 76.47 | 78.22 | +2.28% | 2.29% |
| thinking-75 | serve | 4 | 122.19 | 123.57 | +1.13% | 1.00% |
| thinking-75 | serve | 8 | 140.25 | 144.29 | +2.88% | 1.55% |
| thinking-75 | greedy | 1 | 81.70 | 82.31 | +0.75% | 1.00% |

No cell is worse beyond noise. Four cells are better beyond noise (prose greedy C1, prose serve C8, thinking-75 serve
C4 and C8), but A2 decoded slower than A1 in most cells (code serve C4 108.0 against 137.3), so I do not claim a
decode gain.

### Gate

Full release gate on 2026-11-10, on one boot of this recipe (only the four host paths and the local image tag
changed, 105 of 105 env keys present on both ranks) with the release build of the v1.2.2 image (engine `bd99990`,
the same layers as the published image), drafter D1, card sampler (T=1.0, top_p 1.0, top_k 0) on every request. All
lanes passed: reasoning, tool_turn, tool_only_turn, tc45 (3 of 3), hardmode 93 (bar 88), fidelity 20 of 20 at each
of six depths (15,940 to 247,292 tokens), prefix 16 of 16, long_session, long_decode, corruption 0. Exactness: token
IDs identical to the 2026-10-19 recipe in 32 of 32 sequences at C1 and 32 of 32 at C8. 27 greedy C1 replies
text-identical to the v1.0.1 image. Two more fidelity runs on the same boot after the gate, at 16,072 and 241,157
tokens: 20 of 20 at both depths in both runs. No admission refusal on that boot. Lowest MemAvailable over the boot,
the two extra runs included: 6.6 GiB on rank 0, 8.3 GiB on rank 1. The boot was healthy 280 s after start.

Thinking switch on the same boot, one request each: top-level `"thinking": {"type": "disabled"}` returned 0
reasoning characters, `"enabled"` 57 and no field 57, with the answer "391" in all three.

Engine tests on that image: 407 passed, 19 skipped, 1 failed. The failure
(`tests/cuda/test_dsv41_host_gpu.py::test_spec_drafted_equals_serial_gpu[4]`) also fails on the v1.2.1 base. Five
mutants (GC left on in a capture, the row log reporting the configured rows, the probe ignoring the round's peak, the
probe measuring every decode round, the top-level thinking field ignored) each failed their tests as required.

The A/B boots above ran the earlier build without the thinking switch; on that build the first B boot also passed
the full gate, exactness at C1 and C8 and the 27 greedy replies.

## 2026-10-28: v1.2.0 release recipe

What changed against v1.1.0: the engine only, commit `21090db` (from `bb619cf`), image
`ghcr.io/ursuciprian/ds41-tensorfold:v1.2.0`. Drafter D1, the weights and the v1.1.0 recipe settings are the same;
the recipe adds `TF_DSV41_PREFIX_SHARE: '1024'`, the new default written out.

- Shared-prefix snapshots (`TF_DSV41_PREFIX_SHARE`, default 1024 when the tokenizer's role tokens are known, `0`
  turns it off). When a prompt's system part (the tokens before its first user, assistant or reminder token) is at
  least that many tokens and equals a stored entry's or a prompt in flight's, the engine also saves a snapshot at the
  end of that part, on the 16-token grid. Later prompts over the same system prompt and tools resume there. The
  snapshot at the replay point is kept as before. In my agentic set, 18 to 20 of the 24 prompts in a bucket share a
  system part of about 1.4K or 5.9K tokens with an earlier prompt.
- Admission reclaim (`TF_DSV41_ADMIT_RECLAIM`, default 1, [#11](../../issues/11)). Before a memory refusal (HTTP
  503), both ranks drop the grammar compiler caches, run garbage collection, return freed heap to the system and
  release the pinned host cache, then the floor is checked again. Refusal messages include both ranks' usable memory,
  the price and the rows it was taken at.

Shared servers: neither these snapshots nor the session store (every release) is keyed by client, so time to first
token can show one client that another sent the same long prefix. The recipe is meant for one user or one trusted
team. On a shared multi-tenant server set `TF_DSV41_SESSIONS=0`, which turns off the store and both kinds of reuse;
`TF_DSV41_PREFIX_SHARE=0` alone turns off only the system-part snapshots. The Engram row cache and the compiled
grammar cache stay shared either way. Per-tenant keys: [#13](../../issues/13).

Setup: alternating boots on 2026-10-28 and 2026-10-29, A = v1.1.0 (`bb619cf`), B = v1.2.0 (`21090db`), in the order A
B B A, model `checkpoint-d1` on both. B boots had no prefix-reuse setting, so they ran the default under test. Both
arms used the v1.1.0 release environment. Every arm ran the decode bench, prefill on real text and the agentic
buckets; the first B boot also ran exactness, the 27 greedy C1 replies, the full gate and two more fidelity runs at
16,072 and 241,157 tokens. Before the boots, the image's tests passed (118), and a mutant of the snapshot code (no
snapshot cone at the mark) failed its test as required.

### Agentic C8

My agentic prompt set: multi-turn coding-agent, tool and infrastructure sessions. Three buckets by prompt length, 24
prompts each, sent 8 at a time, each prompt once per boot, up to 1,024 new tokens, 75% greedy and 25% at the card
sampler (T=1.0, top_p 1.0). Pair 1 = boots A1 and B1, pair 2 = B2 and A2. Wall time from the first request to the
last reply. The buckets ran a8k, a16k, a32k in that order on every boot, after the decode bench and the prefill runs.

| Bucket | Prompt tokens | Pair | Wall A → B | Change | Median TTFT A → B | Prompt tok/s A → B | Cached tokens on B |
|---|--:|--:|--:|--:|--:|--:|--:|
| a8k | 7,958 to 8,579 | 1 | 208.8 → 178.2 s | -14.7% | 44.1 → 31.6 s | 944 → 1,107 | 49,808 |
| a8k | | 2 | 184.2 → 173.3 s | -5.9% | 36.1 → 25.6 s | 1,071 → 1,138 | 51,216 |
| a16k | 15,510 to 17,065 | 1 | 333.0 → 249.5 s | -25.1% | 75.1 → 50.1 s | 1,170 → 1,562 | 118,704 |
| a16k | | 2 | 328.7 → 248.6 s | -24.4% | 67.1 → 48.5 s | 1,185 → 1,567 | 118,704 |
| a32k | 28,820 to 33,108 | 1 | 593.2 → 519.2 s | -12.5% | 164.4 → 119.8 s | 1,231 → 1,406 | 100,848 |
| a32k | | 2 | 588.0 → 517.4 s | -12.0% | 139.8 → 106.8 s | 1,242 → 1,411 | 100,848 |

Replies text-identical between A and B on all 24 requests of every bucket in both pairs (144 of 144). Cached tokens
on A: 0 in every bucket. Admission waits 65 / 60 on the A boots and 57 / 59 on the B boots, 0 refusals, 0 reclaims.
One run per bucket per boot, so the spread between the pairs (a8k -14.7% and -5.9%) is the only noise estimate I have
here.

Bucket order matters for B. The first 8 requests of a8k run together before any snapshot of their system part exists,
and a8k resumed from a snapshot on 10 and 11 of its 24 requests (B1, B2). a16k and a32k came after it on the same
boot, with a8k's system-part snapshots stored, and resumed on 24 of 24, the first requests included. So the a16k and
a32k gains include snapshots from an earlier bucket; on a fresh boot those buckets would start like a8k and gain
less. Median TTFT over 24 requests also moves more between runs than wall time does.

### Decode

Aggregate tok/s, 512 tokens (reasoning included for thinking-75), 8 short prompts per workload, median of 2 runs per
boot, pooled per arm. Serve = card sampler (T=1.0, top_p 1.0), greedy = T=0. Noise per cell is the larger of the
A-to-A and B-to-B spread, and at least 1%.

| Workload | Sampler | C | v1.1.0 | v1.2.0 | Change | Noise |
|---|---|--:|--:|--:|--:|--:|
| code | serve | 1 | 95.51 | 95.51 | +0.00% | 1.00% |
| code | serve | 4 | 136.52 | 137.01 | +0.36% | 1.00% |
| code | serve | 8 | 169.20 | 170.41 | +0.71% | 1.52% |
| code | greedy | 1 | 92.95 | 93.01 | +0.06% | 2.53% |
| prose | serve | 1 | 50.43 | 50.68 | +0.50% | 1.00% |
| prose | serve | 4 | 98.00 | 98.41 | +0.42% | 1.95% |
| prose | serve | 8 | 124.36 | 126.81 | +1.97% | 2.74% |
| prose | greedy | 1 | 53.95 | 54.12 | +0.30% | 1.00% |
| thinking-75 | serve | 1 | 75.38 | 76.47 | +1.45% | 1.82% |
| thinking-75 | serve | 4 | 118.93 | 120.04 | +0.93% | 1.56% |
| thinking-75 | serve | 8 | 140.19 | 141.87 | +1.19% | 1.30% |
| thinking-75 | greedy | 1 | 80.03 | 80.26 | +0.29% | 1.00% |

Every cell is within noise. The bench prompts are short and have no shared system part, so the snapshot code does not
run on them.

### Prefill on real text and short-prompt TTFT

The first A/B ran 3 prompts per cell per boot. Each B boot against both A boots:

| Cell | A1 / A2 | B1 | B2 | Noise |
|---|--:|--:|--:|--:|
| 4K prefill, tok/s | 1,115.6 / 1,146.7 | 1,210.9 (+7.05%) | 1,089.3 (-3.70%) | 2.75% |
| 32K prefill, tok/s | 1,617.4 / 2,051.5 | 2,050.1 | 1,673.1 | 23.66% |
| 128K prefill, tok/s | 1,808.8 / 2,148.2 | 1,858.6 | 1,861.0 | 17.15% |
| TTFT chat, s | 0.307 / 0.307 | 0.306 | 0.309 | 1.00% |
| TTFT completions, s | 0.199 / 0.196 | 0.197 | 0.197 | 1.52% |

The 4K cell was better beyond noise on B1 and worse beyond noise on B2. Neither change runs code on this path (no
shared system part, no refusal), and per-request 4K values ranged from 950 to 1,120 tok/s inside one A boot and from
984 to 1,196 inside one B boot, so 3 samples a boot could not settle it. I did not count this run either way. I wrote
a rule for a retest before its first boot: four fresh boots (A B B A), 10 samples per cell per boot; keep v1.2.0 only
if no cell is worse beyond noise when pooled (B1 + B2 against A1 + A2, 20 samples each, noise = the A1-to-A2 spread,
at least 1%) and 4K is not worse beyond noise on either B boot alone. The retest replaces the first run's prefill
verdict, whatever it showed:

| Cell | A, pooled (A1 / A2) | B, pooled (B1 / B2) | Change | Noise | Verdict |
|---|--:|--:|--:|--:|---|
| 4K prefill, tok/s | 1,151.5 (1,261.7 / 1,145.8) | 1,212.7 (1,149.6 / 1,252.4) | +5.32% | 9.63% | noise |
| 32K prefill, tok/s | 1,720.0 (1,725.7 / 1,714.9) | 1,731.8 (1,730.9 / 1,890.1) | +0.68% | 1.00% | noise |
| 128K prefill, tok/s | 1,842.9 (1,836.5 / 1,850.5) | 1,849.3 (1,855.4 / 1,839.5) | +0.35% | 1.00% | noise |
| TTFT chat, s | 0.307 (0.308 / 0.304) | 0.309 (0.317 / 0.308) | +0.65% | 1.14% | noise |
| TTFT completions, s | 0.199 (0.199 / 0.199) | 0.195 (0.194 / 0.195) | -2.26% | 1.00% | better |

4K on each B boot alone: B1 -4.49%, B2 +4.05% against the A boots, noise 9.63%, both within noise. The retest met the
rule. Two single-boot cells sit outside the rule's criteria, and I list them here: chat TTFT on B1 was 3.51% higher
(0.317 s, noise 1.14%), and 32K on B2 was 9.87% higher, where 5 of B2's 10 samples ran at about 2,055 tok/s. The 32K
and 128K cells switch between two levels from boot to boot on both images; the logs tie this to the free memory left
for 2,048-row prefill rounds (not tested directly).

### Gate

Full release gate on the first v1.2.0 boot, card sampler (T=1.0, top_p 1.0, top_k 0) on every request. All lanes
passed: reasoning, tool_turn, tool_only_turn, tc45 (3 of 3), hardmode 91 (bar 88), fidelity 20 of 20 at each of six
depths (15,940 to 247,292 tokens), prefix 16 of 16, long_session, long_decode, corruption 0. Exactness: token IDs
identical to the 2026-10-19 recipe in 32 of 32 sequences at C1 and 32 of 32 at C8. 27 greedy C1 replies
text-identical to the v1.0.1 image. Two more fidelity runs on the same boot after the gate, at 16,072 and 241,157
tokens: 20 of 20 at both depths in both runs. No admission refusal and no reclaim on that boot. Lowest MemAvailable
on rank 0 5.9 GiB to the end of the gate and 5.8 GiB during the two extra runs; rank 1 7.3 GiB.

The reclaim on a diagnostic boot (v1.2.0's reclaim on v1.1.0, the hard floor raised from 4 to 5 GiB so that a cold
248K prompt could not fit after the hardmode suite): 54 reclaims, 51 refusals. Rank 0 freed 0.00 / 0.10 / 0.24 GiB
(min / median / max) per reclaim, rank 1 0.00 / 0.00 / 0.11. The reclaim makes a refusal less likely; the limit in
[#11](../../issues/11) stays.

## 2026-10-25: v1.1.0 release recipe

What changed against v1.0.1, all in the recipe now:

- Engine commit `bb619cf` (from `ee6ff92`), image `ghcr.io/ursuciprian/ds41-tensorfold:v1.1.0`. Every change below
  gives the same tokens: exactness 32 of 32 at C1 and C8 against the 2026-10-19 recipe on each candidate image.
  - Less work outside verify in each round: the draft sampling key is drawn earlier, a few small draft kernels are
    merged, and the Engram warm-up runs later.
  - `TF_DSV41_FIRST_SERIAL=1`: a request's first round verifies its pending token alone, which lowers the time to
    first token on short prompts by 10 to 25 ms.
  - `TF_DSV41_PF_MOE_LEAN=1` plans the prefill MoE without host syncs, and `TF_DSV41_PF_SHARED_SIDE=64` runs the
    shared expert on a side stream in prefill runs of up to 64 rows.
  - `TF_DSV41_PF_ATTN_STREAMS=128` runs the attention projections on parallel streams in prefill runs of up to 128
    rows.
  - `TF_DSV41_INGEST_BATCH=1` lets the drafter take in a round's committed tokens in one batch, and
    `TF_DSV41_DRAFT_GRAPH_SLOTS=8` captures draft graphs for 5 to 8 concurrent requests (with the default 4,
    those draft passes ran without a graph). In an alternating A/B on this image (four boots), the two together
    gave code C8 +3.1%, prose C4 +1.8% and C8 +3.6%, thinking-75 C8 +1.7%, and 3.9% less time to first token on a
    short chat prompt; the other cells were within noise.
- Drafter D1 ([#6](../../issues/6)), below.

Screened on this image and not kept, one boot each against the base boots before and after it: the drafter head
trim (`TF_DSV41_DRAFT_HEAD=trim:32768`: thinking-75 C1 +2.2% but C4 -1.1%), 64 graph rows with all graphs captured
at boot (code lower at C1, C4 and C8), a round table measured again on this image (no cell changed beyond noise),
temperature calibration of the drafter's confidence (six cells lower, code C8 -3.5%), and a small-row dense prefill
kernel (short-prompt time to first token -2%, but code C4 and 4K prefill lower).

Setup: the same weights, hardware, prompts and scripts as before. Booted with sparkrun under the narrow seccomp
profile. The booted recipe differs from the file in [recipes/](recipes/) in host paths, the Engram mount point, the
request log name, the rendezvous address, an extra `SYS_PTRACE` capability, the server default sampler (top_p 1.0
on the boot, 0.95 in the file), and in how the six new knobs went in (`-e` flags at boot). I compared the running
container's environment with the file: the engine settings match. Every benchmark and gate request sends its own
sampler.

### Drafter D1

D1 is the checkpoint's DSpark drafter, refit on the served model's own replies:

- Data: 2.0M tokens of replies from this engine on my pair (prose and long documents, code and structured output,
  chat, tool calls and agentic turns, and some reasoning), 75% greedy and 25% at the card sampler. The benchmark and
  gate prompts were kept out of the training prompts by 13-gram match, and 248 sessions were held out.
- Training: low-rank updates to the drafter's dense matrices (37 matrices) and its norms and heads, with the routed
  experts frozen. The loss is a cross-entropy over the candidates the engine can pick a draft from, on the first
  three draft positions, counted only where the earlier positions were accepted.
- Merge: the update at half strength, merged into the drafter's 6-bit EXL3 layers. Merged, the draft pass costs
  the same as the original drafter's (3.5 to 4.0 ms for both across the four boots below). Applied at serve time
  without the merge, the update made the draft pass 4.5 ms and lost 6% on code at C1. Merged at full strength it
  lost 1.0% and 2.4% on code at C1 in two A/Bs, so I halved it.
- Output: one overlay file of 165 tensors (477 MB) and an index that points the `mtp.*` tensors at it. The main
  model's tensors are untouched. [docs/setup.md](docs/setup.md#drafter-d1) has the install step.

Alternating A/B on the v1.1.0 image, A = the checkpoint's own drafter, B = D1, boots in the order A B B A. Aggregate
tok/s, 512 tokens, median of 2 runs per boot, pooled per arm. Serve = card sampler (T=1.0, top_p 1.0), greedy =
T=0. The noise floor per cell is the larger of the A-to-A and B-to-B spread, and at least 1%.

| Workload | Sampler | C | Checkpoint drafter | D1 | Change | Noise |
|---|---|--:|--:|--:|--:|--:|
| code | serve | 1 | 93.87 | 94.88 | +1.1% | 1.0% |
| code | serve | 4 | 133.60 | 135.31 | +1.3% | 1.0% |
| code | serve | 8 | 168.43 | 169.04 | +0.4% | 1.0% |
| code | greedy | 1 | 91.97 | 92.08 | +0.1% | 1.0% |
| prose | serve | 1 | 44.77 | 49.98 | +11.6% | 1.0% |
| prose | serve | 4 | 88.66 | 96.68 | +9.1% | 2.2% |
| prose | serve | 8 | 117.61 | 125.39 | +6.6% | 4.4% |
| prose | greedy | 1 | 48.03 | 53.52 | +11.5% | 1.0% |
| thinking-75 | serve | 1 | 73.41 | 75.23 | +2.5% | 2.1% |
| thinking-75 | serve | 4 | 117.32 | 119.50 | +1.9% | 1.0% |
| thinking-75 | serve | 8 | 134.92 | 139.80 | +3.6% | 1.0% |
| thinking-75 | greedy | 1 | 80.12 | 79.32 | -1.0% | 1.0% |

Thinking-75 at greedy C1 is at the noise floor here, and it was also lower in the two earlier A/Bs of D1 on the
previous candidate image (-1.2% and -0.8%). I count it as a possible loss of about 1% on that cell. Prefill on
real text and the short-prompt time to first token did not change between the arms.

### Against v1.0.1

The v1.0.1 tables ran three runs per cell; these ran two. At C1 each run is one prompt, so I compare on the runs
both versions share: the same first two prompts and the same seeds. v1.0.1: the two 32-row boots of the graph-rows A/B
below (2026-10-22), runs 1 and 2 of 3. v1.1.0: the two D1 boots above (2026-10-25). Aggregate tok/s, card sampler,
per boot, then the median over the four runs. The versions ran on different days, not alternated.

| Workload | C | v1.0.1, boot 1 / 2 | v1.1.0, boot 1 / 2 | v1.0.1 | v1.1.0 | Change |
|---|--:|--:|--:|--:|--:|--:|
| code | 1 | 92.7 / 93.6 | 94.9 / 94.8 | 93.4 | 94.9 | +1.5% |
| code | 4 | 128.6 / 126.1 | 135.7 / 135.2 | 126.8 | 135.3 | +6.8% |
| code | 8 | 163.6 / 164.4 | 169.1 / 169.0 | 163.8 | 169.0 | +3.2% |
| prose | 1 | 43.8 / 43.9 | 50.0 / 50.0 | 43.9 | 50.0 | +13.9% |
| prose | 4 | 85.5 / 85.1 | 96.7 / 96.7 | 85.5 | 96.7 | +13.0% |
| prose | 8 | 113.3 / 112.8 | 125.6 / 125.1 | 113.3 | 125.4 | +10.7% |
| thinking-75 | 1 | 73.1 / 72.9 | 75.2 / 75.3 | 72.8 | 75.2 | +3.3% |
| thinking-75 | 4 | 114.7 / 114.1 | 119.7 / 118.8 | 114.1 | 119.5 | +4.7% |
| thinking-75 | 8 | 133.1 / 130.9 | 139.9 / 139.8 | 132.3 | 139.8 | +5.7% |

Code at C4 varied from 127 to 136 tok/s across the four v1.0.1 boots of the graph-rows A/B, so part of its +6.8%
can be boot noise. The per-stream median at C8 was 21.8 tok/s on code, 16.6 on prose and 23.9 on thinking-75.
Median time to first token at C1 went from 0.29 to 0.24 s (code), 0.27 to 0.22 s (prose) and 0.47 to 0.41 s
(thinking-75). At C4 thinking-75 went the other way, 0.54 to 0.66 s; code (0.58 to 0.54 s) and prose (0.44 to
0.37 s) went down.

Three runs per cell, the same method as the v1.0.1 tables: one boot of the exact release recipe (2026-10-25, every
served env key checked against the recipe file), the same prompts and seeds as the v1.0.1 runs on all 117 requests.
v1.0.1: mean of the two 32-row boots, median of 3 runs each. Aggregate tok/s, card sampler. One boot carries about
2% boot noise per cell.

| Workload | C | v1.0.1 | v1.1.0 | Change | v1.1.0 runs |
|---|--:|--:|--:|--:|--:|
| code | 1 | 88.7 | 92.8 | +4.6% | 92.8 / 95.8 / 81.6 |
| code | 4 | 127.9 | 136.0 | +6.3% | 136.0 / 135.1 / 136.3 |
| code | 8 | 163.8 | 168.7 | +3.0% | 166.8 / 169.5 / 168.7 |
| prose | 1 | 44.2 | 49.4 | +11.6% | 50.7 / 49.4 / 47.9 |
| prose | 4 | 85.1 | 96.9 | +13.8% | 97.6 / 96.9 / 95.0 |
| prose | 8 | 111.5 | 124.6 | +11.7% | 124.6 / 127.2 / 122.6 |
| thinking-75 | 1 | 74.7 | 75.4 | +1.0% | 75.4 / 74.9 / 83.5 |
| thinking-75 | 4 | 115.9 | 119.6 | +3.2% | 117.2 / 119.6 / 127.5 |
| thinking-75 | 8 | 133.6 | 141.6 | +5.9% | 141.6 / 136.7 / 147.6 |

The third code prompt at C1 is the slow one (81.6 tok/s here, 77.3 on v1.0.1), which is why the median of three
(92.8) sits below the two-run figure above (94.9).

### Prefill on real text

Same prompts and script as the v1.0.1 real-text table below (`max_tokens` 1, fresh nonce, one request at a time,
three prompts per size). Median per boot, then over all six prompts:

| Prompt tokens | Boot 1 / 2, tok/s | Six prompts, tok/s | TTFT | v1.0.1, tok/s |
|--:|--:|--:|--:|--:|
| about 4,120 | 1,214 / 1,114 | 1,122 | 3.7 s | 1,131 |
| about 32,790 | 1,713 / 1,690 | 1,701 | 19.3 s | 1,665 |
| about 131,090 | 1,842 / 1,842 | 1,842 | 71.2 s | 1,831 |

4K is noisy: its six prompts gave 1,045 to 1,256 tok/s. 32K and 128K are 2.2% and 0.6% above v1.0.1, one boot
there against two here. Time to first token on a short prompt (one sentence, `max_tokens` 1, median of 10 over two
boots): 0.316 s on `/v1/chat/completions` (0.338 on v1.0.1) and 0.201 s on `/v1/completions` (0.225).

### Gate

Full release gate on the first D1 boot, card sampler (T=1.0, top_p 1.0, top_k 0) on every request. All lanes passed:

| Lane | Result |
|---|---|
| reasoning | thinking on and off both answer 391 to 17*23; reasoning only when on |
| tool_turn | answered from the tool result, no new call |
| tool_only_turn | reasoning present, 7,006,652 in the answer, earlier reasoning kept in the prompt |
| tc45 | calculator call in 3 of 3 tries (bar 1 of 3) |
| hardmode | agentic tool-use suite at T=1.0: score 91 (bar 88) |
| fidelity | 20 of 20 identifiers exact at each of six depths, prompts of 15,940 to 247,292 tokens (bar 20 of 20 to 64K, 19 of 20 above) |
| prefix | 16 of 16 codes exact, 4 concurrent 4-turn chats on a shared prefix, prompts of 9,596 to 9,672 tokens |
| long_session | 29,026 tokens decoded over 9 turns, no loop (bar 28K) |
| long_decode | reached the 32,768-token cap without a loop (the gate logs this as a warning) |
| corruption | 0 corrupted characters in two 1024-token essays and the other probes' text |
| exactness | token IDs identical to the 2026-10-19 recipe in 32 of 32 sequences at C1 and 32 of 32 at C8 |

Also on that boot: 27 greedy C1 replies (9 categories, 3 each) text-identical to the same set on the v1.0.1 image,
and two more fidelity runs at 241,157 tokens, both 20 of 20. Lowest MemAvailable 6.0 GiB, during the gate.

The fidelity probe at 241K to 247K tokens has an intermittent miss. Across the 17 runs at that depth since
2026-10-24 (gates and retests on this release's candidates), 2 had items with no answer: 16 of 20 on the first gate
of the v1.1.0 engine (checkpoint drafter, without the two knobs above) and 17 of 20 on a retest with the two knobs
(checkpoint drafter). No run had a wrong answer. The cause is admission, not the model: in each of the two runs the
server log has exactly as many `admission refused` lines as there were items without an answer. A cold prefill of
241K to 247K tokens needs about 0.55 GiB above the 4 GiB memory floor, and rank 0 had 4.48 to 4.52 GiB usable after
heavier probes on the same boot, so the request got HTTP 503 and the probe counted it as no answer. A refused request
does not fill the prefix cache, so the next one is cold too, which is why the misses came 3 or 4 in a row.
On a fresh boot of the v1.1.0 recipe with D1, 10 runs of the 8K and 248K rungs (400 requests, 50 of them cold) were
all exact, with 0 refusals and identical replies across all 10 runs. The floor and the gate are unchanged; the next
step is to find what holds the extra memory after the heavy probes.

## Earlier releases at a glance

| | 2026-10-18 baseline | 2026-10-19 | 2026-10-21, v1.0.0 |
|---|--:|--:|--:|
| Decode C1, code | 74.7 tok/s | 75.3 tok/s | 90.5 tok/s |
| Decode C1, prose | 41.8 tok/s | 39.3 tok/s | 44.6 tok/s |
| Decode C1, thinking-75 | 61.3 tok/s | 63.3 tok/s | 74.9 tok/s |
| Decode aggregate C8, code | 139 tok/s | 144 tok/s | 167 tok/s |
| Decode aggregate C8, thinking-75 | 106 tok/s | 117 tok/s | 136 tok/s |
| Prefill C1, 4K / 32K / 128K, repeated text | 614 / 906 / 917 tok/s | 1,405 / 2,421 / 2,394 tok/s | 1,262 / 2,424 / 2,391 tok/s |
| Prefill C1, 4K / 32K / 128K, real text | | | 1,131 / 1,665 / 1,831 tok/s (v1.0.1, 2026-10-22) |
| Sampler in the decode rows | T=1.0, top_p 0.95 | T=1.0, top_p 1.0 (card) | T=1.0, top_p 1.0 (card) |
| DeepSeek's card sampler | crashes both ranks | works (GPU sampler) | works (GPU sampler) |
| Release gate | quality smoke only | 4 lanes pass | full gate, all lanes pass |

Median of 3 runs per cell. The baseline's decode rows use top_p 0.95, because the card sampler crashed that image.
At top_p 0.95, 2026-10-21 gives 89.3 tok/s at C1 and 169.8 tok/s aggregate at C8 on code. Prefill at 4K C1 varies
from boot to boot: on 2026-10-19 two boots of one configuration gave 1,205 and 1,425 tok/s, and the three 4K prompts
of the 2026-10-21 run gave 1,211, 1,262 and 1,488 tok/s.

## 2026-10-22: v1.0.1 release recipe

v1.0.1 is the v1.0.0 image with notice changes only (same engine commit `ee6ff92`). The release recipe differs from
the 2026-10-21 boots in three settings: a KV pool of 1,048,576 tokens ([#8](../../issues/8)), the engine's default
session store (on), and `TF_DSV41_GRAPH_ROWS_MAX=32`, which I set from the A/B below. Two full gate runs passed on
these settings (one with the 1M pool alone, one with all three changes): every lane, exactness 32 of 32 at C1 and
C8, lowest MemAvailable 6.7 GiB.

Graph rows A/B, same image and recipe, boots in the order 64, 32, 32, 64. Card sampler (T=1.0, top_p 1.0), 512-token
replies, aggregate tok/s, median of 3 per boot:

| Workload | C | 64 (default), boot 1 / 2 | 32, boot 1 / 2 |
|---|--:|--:|--:|
| code | 1 | 88.2 / 89.2 | 88.0 / 89.4 |
| code | 4 | 135.6 / 127.8 | 128.7 / 127.2 |
| code | 8 | 155.8 / 159.1 | 163.1 / 164.4 |
| prose | 1 | 44.3 / 44.4 | 44.2 / 44.3 |
| prose | 4 | 85.0 / 85.2 | 85.5 / 84.7 |
| prose | 8 | 112.8 / 113.1 | 112.0 / 111.1 |
| thinking-75 | 1 | 74.7 / 75.0 | 75.0 / 74.4 |
| thinking-75 | 4 | 117.4 / 115.7 | 116.8 / 115.0 |
| thinking-75 | 8 | 133.8 / 133.3 | 134.4 / 132.9 |

32 rows gives code at C8 about 4% more; the other cells move within run-to-run noise. The decode tables in the
next section ran on the 2026-10-21 settings; on the release recipe code at C8 lands at 163-164 instead of 167.5.

### Prefill on real text

The prefill tables in the older sections use one paragraph repeated after a fresh nonce. I measured the release
recipe again with real text: a fixed shuffle of the docs, changelogs, Python package docs and license texts on a
Spark, cut with the model's tokenizer to the target length, a different slice for every prompt, a fresh nonce at the
start, `max_tokens` 1, one request at a time (C1), median of 3.

| Prompt tokens | Real text tok/s | TTFT | Repeated paragraph tok/s (2026-10-21) |
|--:|--:|--:|--:|
| 4,116 | 1,131 | 3.6 s | 1,262 |
| 32,790 | 1,665 | 19.7 s | 2,424 |
| 131,093 | 1,831 | 71.6 s | 2,391 |

Real text is 10% slower at 4K, 31% at 32K and 23% at 128K. I have not isolated the cause yet. The three prompts per
size gave 1,068 / 1,131 / 1,147, 1,641 / 1,665 / 1,672 and 1,763 / 1,831 / 1,835 tok/s. A first run with prompts cut
by character count (3,000 to 165,000 tokens) gave the same picture. Lowest MemAvailable 7.2 GiB.

Time to first token on a short prompt (one sentence, `max_tokens` 1, median of 5): 0.338 s on `/v1/chat/completions`
and 0.225 s on `/v1/completions`.

## 2026-10-21: v1.0.0 (cand4)

What changed against 2026-10-19, all in the recipe now:

- Depth policy. `TF_DSV41_DEPTH=ratio` picks each round's draft length to maximize expected tokens per unit of
  round time. It prices a round from a table of measured wall times for a whole single-request round by verify rows
  1 to 8 (`TF_DSV41_ROUND_MS=26.26,31.08,35.93,40.52,43.32,46.42,51.29,54.28`, in ms). Draft cap 5 (3 before),
  joint depth mode 2 for rounds with several requests (`TF_DSV41_DEPTH_JOINT=2`, 0 before) ([#2](../../issues/2)).
- Two scheduling knobs, set on every measured boot: `TF_DSV41_ADMIT_HOLD_MS=10` and
  `TF_DSV41_PREFILL_FIRST_ROWS=16384`.
- Cheaper verify rows. `TF_DSV41_MHC_FIN_CTAS=8` spreads the mHC finish over up to 8 CTAs, and
  `TF_DSV41_RG_SEL_ROWS=2` with `TF_DSV41_RG_NARROW=4` (2 before) changes how the router kernel handles small row
  counts. The kernels produce the same bits ([#3](../../issues/3)).
- The Engram gate runs in a C worker (`TF_DSV41_ENGRAM_CGATE=1`) that reads rows with io_uring. Docker's default
  seccomp profile refuses io_uring, so the recipe now uses `recipes/seccomp-io-uring.json`: Docker's default
  profile plus the three io_uring syscalls. The decode and prefill tables below were measured with seccomp off
  for the container. A later boot under the narrow profile had io_uring active, passed the full gate, and its
  greedy probe (set b 90.0 / 49.4 / 135.2, set a 83.1 / 46.9 / 99.2 tok/s) is 0.2 to 1.0 tok/s (under 1%)
  below the slowest of four other boots with these settings on three of six cells, and within their range on the
  other three.
- Metrics endpoint. `GET /metrics` on the serving port returns Prometheus text: requests, errors, prompt,
  completion and cached tokens, decode rounds, drafted and accepted draft tokens, decode and prefill seconds.
- Not in this release: the drafter head trim ([#4](../../issues/4)). The boot log reports the full draft head.

Setup: engine image `ds41-tf:cand4`, built from engine commit `ee6ff92`, published as
`ghcr.io/ursuciprian/ds41-tensorfold:v1.0.0`. Same weights, hardware, prompts and script as before. Booted with
sparkrun. The booted recipe differs from the file in [recipes/](recipes/) in host paths, the Engram mount point,
the request log name, the rendezvous address, an extra `SYS_PTRACE` capability for debugging, the server
default sampler (top_p 1.0 on the boot, 0.95 in the file), and seccomp unconfined instead of the narrow profile. Every benchmark and gate request sends its own sampler,
so the server default did not apply.

### Decode

Tokens per second, DSpark drafts on. "Stream" is the median per-stream rate, "aggregate" is all streams together.
Median of 3.

| Workload | Sampler | C1 | C2 stream | C2 aggregate | C4 stream | C4 aggregate | C8 stream | C8 aggregate |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| code | T=1.0, top_p 1.0 | 90.5 | 58.6 | 111.6 | 33.5 | 129.7 | 21.7 | 167.5 |
| code | T=1.0, top_p 0.95 | 89.3 | 59.0 | 114.9 | 35.2 | 134.8 | 21.9 | 169.8 |
| prose | T=1.0, top_p 1.0 | 44.6 | 33.5 | 65.5 | 23.8 | 86.5 | 15.4 | 113.9 |
| prose | T=1.0, top_p 0.95 | 45.7 | 35.1 | 66.7 | 24.2 | 90.7 | 15.4 | 115.1 |
| thinking-75 | T=1.0, top_p 1.0 | 74.9 | 51.6 | 97.8 | 39.2 | 116.7 | 24.1 | 136.0 |
| thinking-75 | T=1.0, top_p 0.95 | 73.7 | 55.7 | 101.2 | 41.0 | 114.5 | 24.3 | 142.8 |

T=1.0 with top_p 1.0 is DeepSeek's card sampler; top_p 0.95 is the recipe's server default and the 2026-10-18
baseline's sampler. Median time to first token with the card sampler was 0.30 s (code), 0.25 s (prose) and 0.43 s
(thinking-75) at C1, and 0.58, 0.45 and 0.70 s at C8.

Method as before: 8 short prompts per workload, one untimed warmup request, a distinct seed per request, 3 repeats.
The decode cap is 512 tokens for every workload, thinking-75 included (reasoning tokens count); the 2026-10-19
rows ran with the same cap. A C1 repeat runs one prompt, so the three C1 repeats are three different prompts and
their spread comes mostly from the prompts: code under the card sampler gave 78.2, 90.5 and 99.1 tok/s.

Against 2026-10-19, card sampler, same prompts and caps: C1 code 75.3 to 90.5, prose 39.3 to 44.6, thinking-75
63.3 to 74.9; C8 aggregate code 144.2 to 167.5, prose 89.8 to 113.9, thinking-75 116.8 to 136.0.

### Prefill

| Prompt | C1 tok/s | C1 TTFT | C4 aggregate tok/s | C4 TTFT |
|--:|--:|--:|--:|--:|
| 4K | 1,262 | 3.1 s | 1,407 | 11.7 s |
| 32K | 2,424 | 13.5 s | 2,397 | 54.3 s |
| 128K | 2,391 | 54.8 s | 2,383 | 220.0 s |

Same method as before (fresh nonce per prompt, `max_tokens` 1, median of 3). The 4K C1 cell varies from boot to
boot and from prompt to prompt: the three 4K prompts in this run gave 1,211, 1,262 and 1,488 tok/s, and on
2026-10-19 two boots of one configuration gave medians of 1,205 and 1,425 tok/s. I do not read the change from
1,405 (2026-10-19) to 1,262 as a regression. At C1, 32K and 128K are within 0.2% of 2026-10-19; at C4, 32K went
from 2,214 to 2,397 tok/s and 4K from 1,401 to 1,407. MemAvailable stayed at or above 8.1 GiB
on both ranks from boot to the end of these runs.

### Gate

The full release gate ran on the same image and settings on 2026-10-21, with one difference: that boot used the
previous round table (`TF_DSV41_ROUND_MS=26.76,31.95,37.59,41.84,45.66,49.37,54.14,57.53`). I fitted the shipped
table from probes on that boot, and the decode and prefill tables above ran with it. Sampler T=1.0, top_p 1.0,
top_k 0 on every gate request. A second full gate ran later the same day on the exact recipe in this repo (the
shipped round table and the narrow seccomp profile): every lane passed again, exactness 32 of 32 at C1 and at C8,
lowest MemAvailable 7.5 GiB. All lanes passed on the first gate:

| Lane | Result |
|---|---|
| reasoning | thinking on and off both answer 391 to 17*23; reasoning only when on |
| tool_turn | answered from the tool result, no new call |
| tool_only_turn | reasoning present, 7,006,652 in the answer, earlier reasoning kept in the prompt |
| tc45 | calculator call in 3 of 3 tries (bar 1 of 3) |
| hardmode | agentic tool-use suite at T=1.0: score 91 (bar 88) |
| fidelity | 20 of 20 identifiers exact at each of six depths, prompts of 15,940 to 247,292 tokens (bar 20 of 20 to 64K, 19 of 20 above) |
| prefix | 16 of 16 codes exact, 4 concurrent 4-turn chats on a shared prefix, prompts of 9,596 to 9,672 tokens |
| long_session | 29,026 tokens decoded over 9 turns, no loop (bar 28K) |
| long_decode | reached the 32,768-token cap without a loop (the gate logs this as a warning) |
| corruption | 0 corrupted characters in two 1024-token essays and the other probes' text |
| exactness | token IDs identical to the 2026-10-19 recipe in 32 of 32 sequences at C1 and 32 of 32 at C8 |

The exactness lane records 8 prompts, each greedy and at T=1.0 with seeds 11, 22 and 33, 256 tokens each, and
compares them with the same recording from the 2026-10-19 recipe. That recipe drafts with the older depth policy
(cost policy, cap 3), so the new depth policy left the tokens unchanged on these 32 sequences. MemAvailable stayed
at or above 7.4 GiB on both ranks during the gate.

The fast prefill comparison against the exact kernels (top-1 agreement 0.9982, mean KL 7.8e-4) is from 2026-10-19
and was not re-run on this image.

### Greedy decode on the gate boot

Same boot as the gate (previous round table), T=0, same prompts and method as the decode table. Median of 3.

| Workload | C1 | C2 stream | C2 aggregate | C4 stream | C4 aggregate | C8 stream | C8 aggregate |
|---|--:|--:|--:|--:|--:|--:|--:|
| code | 94.5 | 62.7 | 123.9 | 36.6 | 142.8 | 22.5 | 174.0 |
| prose | 49.4 | 36.8 | 71.7 | 25.5 | 94.0 | 16.2 | 119.4 |
| thinking-75 | 84.3 | 58.1 | 102.6 | 39.6 | 125.4 | 26.1 | 152.1 |

On the same boot, a single-request greedy probe (up to 384 tokens, 3 repeats, identical text on every repeat) gave a
median of 86.4 (code), 47.7 (prose) and 101.8 tok/s (structured output) on one prompt set, and 92.2, 50.1 and 138.0
tok/s on a second set.

## 2026-10-19: fast prefill and the GPU sampler

What changed against the baseline, all in the recipe now:

- `TF_DSV41_PREFILL_KERNELS=fast` with a tuned grouped-GEMM table baked in the image (`TF_DSV41_GM_TUNE`), and
  2048-row prefill chunks (`TF_DSV41_PREFILL_CHUNK` and `TF_DSV41_PREFILL_ROWS`, 1536 before).
- `TF_DSV41_GPU_SAMPLE=1`: sampling runs on the GPU for every sampler, so DeepSeek's card sampler (T=1.0,
  top_p 1.0) works. On the baseline image it crashed both ranks.

Same weights, hardware, prompts and script as the baseline; the engine is a newer local build of the same source.
Booted with sparkrun.

### Decode

Tokens per second, T=1.0 top_p 1.0 (the card sampler), DSpark drafts on. Median of 3.

| Workload | C1 | C2 stream | C2 aggregate | C4 stream | C4 aggregate | C8 stream | C8 aggregate |
|---|--:|--:|--:|--:|--:|--:|--:|
| code | 75.3 | 47.8 | 92.0 | 29.3 | 113.9 | 18.8 | 144.2 |
| prose | 39.3 | 28.0 | 55.3 | 19.3 | 70.0 | 12.3 | 89.8 |
| thinking-75 | 63.3 | 43.2 | 81.9 | 34.1 | 101.5 | 21.5 | 116.8 |

Median time to first token at C1 was 0.27 s (code), 0.25 s (prose) and 0.36 s (thinking-75); at C8 0.87, 0.69
and 1.04 s.

### Prefill

| Prompt | C1 tok/s | C1 TTFT | C4 aggregate tok/s | C4 TTFT |
|--:|--:|--:|--:|--:|
| 4K | 1,405 | 2.8 s | 1,401 | 11.7 s |
| 32K | 2,421 | 13.5 s | 2,214 | 59.2 s |
| 128K | 2,394 | 54.7 s | 2,395 | 218.8 s |

Same method as the baseline (fresh nonce per prompt, `max_tokens` 1, median of 3). With 2048-row chunks, both
ranks kept 7.7-8.2 GiB MemAvailable under the 128K prefill.

### Exactness and gate

- Fast prefill against the exact kernels, logits over 8 prompts x 2048 teacher-forced positions (16,376 compared):
  top-1 agreement 0.9982 (bar 0.995), mean KL 7.8e-4 (bar 1e-3).
- Gate lanes passed on this build: prefix, long session, long decode, corruption.
- Not run yet on this build: hardmode and fidelity up to 248K. They decide the image release.

## 2026-10-18 baseline

### Setup

- Recipe: [recipes/deepseek-v4.1-flash-1017-2x-dgx-spark.yaml](recipes/deepseek-v4.1-flash-1017-2x-dgx-spark.yaml),
  booted with `sparkrun run`. The measured boot had the same engine and kernel settings. The recipe file here
  differs from it in host paths, the Engram mount point inside the container (`/engram`), the request log file
  name, the rendezvous address (passed with `-e DS41_MASTER` now, set in the recipe then) and the server default
  sampler (top_p 1.0 then, 0.95 now). Every request in the matrix sent its own sampler, so the server default did
  not apply. This exact file has passed a sparkrun dry run; I have not booted it yet.
- Engine image: my local build of the TensorFold-based engine. The published `ghcr.io/ursuciprian/ds41-tensorfold`
  image will be built from the same source once the gate passes.
- Weights: `LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw` @ `afc7aa0a`, Engram tables from
  `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e10`, packed per rank.
- Hardware: 2x DGX Spark (GB10), CX-7 back to back, both RoCE rails, kernel `6.17.0-1032-nvidia`, headless.
- Benchmark script: [gate/bench.py](gate/bench.py), OpenAI API only.

### Decode

Tokens per second. "Stream" is the median per-stream rate, "aggregate" is all streams together.

| Workload | Sampler | C1 | C4 stream | C4 aggregate | C8 stream | C8 aggregate |
|---|---|--:|--:|--:|--:|--:|
| code | T=0 | 74.4 | 31.8 | 120 | 18.7 | 144 |
| code | T=1.0, top_p 0.95 | 74.7 | 30.8 | 118 | 18.3 | 139 |
| prose | T=0 | 44.6 | 21.6 | 80 | 12.5 | 94 |
| prose | T=1.0, top_p 0.95 | 41.8 | 20.2 | 76 | 12.2 | 92 |
| thinking-75 | T=0 | 69.9 | 37.2 | 92 | 22.1 | 115 |
| thinking-75 | T=1.0, top_p 0.95 | 61.3 | 37.4 | 90 | 23.5 | 106 |

Method:

- 8 prompts per workload ([gate/data/bench_prompts.json](gate/data/bench_prompts.json)), short (a few hundred
  tokens). code and prose run with thinking off; thinking-75 runs with thinking on at effort 75, and its reasoning
  tokens count.
- Decode cap 512 tokens for code and prose, 1024 for thinking-75 (reasoning included).
- Per-stream rate = (completion_tokens - 1) / (time of last token - time of first token), so time to first token
  is excluded. Aggregate = tokens of the round / decode window of the round.
- Each request has its own seed. One untimed warmup request, then 3 repeats; the table shows the median.
- DSpark drafting is on in every cell. Its drafts are exact: replies match what the model decodes without them.
- The cells at T=1.0 with top_p 1.0 (DeepSeek's card sampler) are missing because that sampler crashes this image
  (see the README's Status section).

### Prefill

| Prompt | C1 tok/s |
|--:|--:|
| 4K | 614 |
| 32K | 906 |
| 128K | 917 |

Method: one request at a time, `max_tokens` 1, a fresh nonce at the start of each prompt so nothing comes from a
prefix cache, rate = prompt_tokens / time to first token, median of 3. Exact prefill kernels, as in the recipe.
Under the 128K prefill both ranks kept 8.4-8.7 GiB MemAvailable (MemFree 1.2-2.0 GiB).

### Quality smoke

All four checks passed:

| Check | Result |
|---|---|
| multi-turn | recalled an earlier turn and answered the arithmetic follow-up |
| tool call, then a tool-result turn | called the declared weather tool, then answered from its result |
| needle at 35,259 prompt tokens | retrieved the planted code exactly (39 s wall) |
| 2048-token decode, T=0 and T=1.0 | no repeated lines, distinct 8-grams 0.999 and 1.0, stopped at the length cap |

This smoke ran on my first build of the same engine with the same weights and settings, during bring-up. The
full gate ([gate/](gate/)) is the bar for publishing the image, and it has not been run green on this image yet.

### A vLLM EXL3 build on the same weights

During bring-up I also served the same EXL3 weights and Engram packs with a vLLM EXL3 build, to pick the engine.
Both engines passed the same quality smoke. These numbers come from different probes than the matrix above, so
each row compares the two engines under one method only.

| Probe | vLLM EXL3 build | TensorFold-based engine, same day |
|---|--:|--:|
| C1 decode, code, T=0, 512 tokens, median of 3 | 36.1 | 67.2 |
| C1 decode, prose, T=0, 512 tokens, median of 3 | 25.6 | 42.6 |
| C1 decode, thinking-75, one pass, no warmup | 45.6 | 79.0 |
| C1 prefill, prompts of about 520 tokens | 604-616 | 413-451 |

The vLLM build leads C1 prefill on short prompts. The TensorFold-based engine leads decode, which is why the
recipe uses it. The same-day TensorFold numbers differ from the matrix above because they came from other probes
and from the first bring-up build, a few hours earlier.
