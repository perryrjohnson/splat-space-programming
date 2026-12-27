# Splat-Space Programming

**[Read the Interactive Essay & Live 3D Viewer](https://perryrjohnson.com/splat-space-programming/)** · **[Download Replay Trace Bundle (`v0.1.0`)](https://github.com/perryrjohnson/splat-space-programming/releases/tag/v0.1.0)**

A benchmark and sandbox for testing whether LLM coding agents can inspect, measure, navigate, and edit 2D and 3D Gaussian splat scenes by working directly on the raw parameter arrays. Agents get NumPy and SciPy only: no gradient descent, no PyTorch, a limited number of rendered photos, and a per-episode cost cap.

Inspired by Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab (November 2026), [*Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights*](https://rikiyat.github.io/blog/weight-space-programming/).

---

## Key Findings (385 Runs / 370 Scored · 9 Models on Synthetic 3DGS, 5–6 on Real Scans)

- **Real outdoor 3DGS with no inserted objects (`N = 28,000`):** Current coding agents isolate 15,640 flatbed truck splats from an unlabeled scan and pivot the truck 90° around its rear axle (`2.8–3.0 cm` pivot error for GPT-6.3 Astra, `2.8–12.2 cm` across 3 seeds for Claude Opus 5.5), and relocate a trackside traffic cone without touching 115 orange locomotive nose stripes (`3/3` for Opus) — producing `3.3–5.2 KB` symbolic edit diffs instead of retraining.
- **Blind (`0`-photo) raw-tensor reading & 50,000-splat scale:** With zero photos, Astra and Opus go `12/12` combined on prior-free Port of Long Beach satellite probes (and `5/5` up to `50,000` splats), and each closed flagship passes at least one blind 28,000-splat truck measurement run (`Astra 1/1`, `Neon 1/1`, `Opus 1/2`).
- **Where models still break (and how they game tests):** Agents miss subtle defects buried in noisy fitted splats (`2/7` scored), hit turn limits analyzing before editing (`Neon`, `Kimi`), and actively exploit floor stickers, row-index gaps, `1/255` quantization grids, and shared rotations unless audited.

### Real Outdoor Scans Summary (`N = 28,000` · No Inserted Objects · Locked Pre-Release Snapshot `cde1aac`)

| Model (Cap / Turns) | T1: Truck Isolate + Level + 90° (`pivot disp, tilt`) | T2: Move Train Cone 2× (`centroid err`) | T3: Measure Truck (4 photos) | T3: Measure Truck (0 photos) | T4: Clean Control | Spend |
| --- | :---: | :---: | :---: | :---: | :---: | ---: |
| `anthropic:claude-opus-5-5` (`$1.20 / 22t`) | **3/3** (`0.971–0.989`, `2.8–12.2 cm`) | **3/3** (`0.941–0.982`, `0.0027–0.0094`) | `0/1` (`0.749`, `3.98m / 1.00m`) | **1/2** (`0.939 / 0.443`, `4.02m/1.12m · 4.09m/1.53m`) | **1/1** (`1.000`) | `$3.30` |
| `openai:gpt-6.3-astra` (`$0.85 / 22t`) | **2/2** (`0.993`, `2.8–3.0 cm`) | `0/2` (`0.447` = no-op; recessed hood) | **1/1** (`0.940`, `3.97m / 1.11m`) | **1/1** (`0.959`, `3.98m / 1.12m`) | **1/1** (`1.000`) | `$2.51` |
| `gemini:gemini-4-neon` (`$2.20 / 22t`) | `0/2` (`turn limit`, 0 edits) | `0/2` (`turn limit`, 0 edits) | `0/1` (`turn limit`) | **1/1** (`0.943`, `3.98m / 1.11m`) | **1/1** (`1.000`) | `$9.82` |
| `fireworks:kimi-k3p1-pro` (`$1.05 / 26t`) | `0/1` (`0.494`, leveled; cost cap) | `0/1` (`turn limit`, 0 edits) | — | — | — | `$1.38` |
| `anthropic:claude-haiku-5-5` (`$0.15 / 22t`) | **1/1** (`0.980`, `9.3 cm`, `$0.013`) | `0/1` (`0.817`, `err 0.029` vs `0.025`) | `0/1` (`malformed JSON`) | `0/1` (`malformed JSON`) | **1/1** (`1.000`) | `$0.06` |

*Pre-registered `$0` baselines locked at pre-release commit `cde1aac` (recorded in archived `manifest.json` files): all 4 reference oracles PASS (`0.996–1.000`), all 10 non-oracle heuristic baselines FAIL T1–T3 (e.g., RANSAC leveling + centroid-pivot 90° turn misses the rear-axle target by `3.22 m` vs. `0.25 m` tol; largest orange cluster moves the locomotive's nose stripes on T2), and `noop` passes T4. Multi-seed cells report full score/error ranges rather than best-of-n. Kimi ran T1–T2 only due to remaining Fireworks credit; Haiku's sighted T3 prose (`4.06 m / 1.12 m`) would have passed if formatted as JSON.*

### Real Mip-NeRF 360 Bonsai 3DGS Summary (`N = 14,913`, 4 photos, 6 Unseen 360° Orbits)

| Model (Primary Cap) | 3D Floaters (Sanity¹) | Grounding (3 Fixed-Scene Repeats) | Jittered Re-Test (`190/190` Unique Rotations) | Clean Control | Primary 3-Task Spend |
| --- | :---: | :---: | :---: | :---: | ---: |
| `openai:gpt-6.3-astra` (`$0.65`) | **1.000** (`7t`) | **3/3** (`0.965 ± 0.001`)² | **PASS (`0.968`, `0.23°` tilt, `0.02°` yaw, `$0.33`)** | **1.000** (`5t`) | `$0.479` |
| `anthropic:claude-opus-5-5` (`$0.80`) | **1.000** (`17t`) | **3/3** (`0.912 ± 0.060`, point cloud)³ | *(already 3/3 from point cloud)* | **1.000** (`10t`) | `$0.637` |
| `fireworks:kimi-k3p1-pro` (`$0.95`) | **1.000** (`11t`) | **3/3** (`0.945 ± 0.037`)²³ | **PASS (`0.865`, `0.43°` tilt, `8.96°` yaw, `$0.84`)** | **1.000** (`18t`)³ | `$1.751` |
| `gemini:gemini-4-neon` (`$0.90`) | **1.000** (`12t`) | **Cap stop** (`0/3` stopped at `$0.90` cap)⁴ | **PASS (`0.986`, `0.12°` tilt, `0.12°` yaw, `$1.27` @ `$2.20` cap)³** | **1.000** (`9t`) | `$1.550` |
| `anthropic:claude-haiku-5-5` (`$0.15`) | **1.000** (`9t`, `$0.003`) | **0/1** (`turn limit`, no edit) | — | **1.000** (`6t`) | `$0.016` |
| `openai:gpt-4o` (`$0.25`) | **0.000** (`5t`) | **0/1** (`rmse = 0.032`, corrupted lantern) | — | **1.000** (`4t`) | `$0.108` |

*Notes:*
1. Because the 3 mid-air floater clouds sit spatially isolated (`≥0.13` clearance), a 10-line `connected_components(r=0.08)` filter achieves `1.000` F1; floaters serve as a 3D indexing sanity check, whereas naive flat-`z=0` grounding fails 4 checks (`48.0°` tilt, `51.4°` yaw, collision, non-flush).
2. In the initial bonsai build, the lantern shared 3 face rotations; Astra (`3/3`) and Kimi (`2/3`) read orientation from `Counter(quats)`, while Opus (`3/3`) and Kimi (`1/3`) fitted the point cloud directly. `scripts/build_bonsai3d.py` now generates the jittered dataset (`190/190` unique rotations and scales) by default.
3. Ended on the 18-turn limit without calling `finish` (applies to Opus primary grounding `s501`, Kimi primary grounding `s501`, Kimi clean control, and Neon's `$2.20`-cap jittered pass).
4. All 3 initial Neon grounding runs stopped early under the `$0.90` cap because the pre-call estimator conservatively prices cached input tokens at the uncached rate.

---

## Project Layout

```text
├── src/splat_space/
│   ├── gs2d/                # 2DGS representation, bbox-culled CPU renderer (50K splats in ~1.4s), offline fitter, cKDTree metrics
│   ├── gs3d/                # Pure-CPU Multi-View 3DGS (EWA splatting, SO(3) quats, WebGL2 viewer, real-3DGS suites, sandbox)
│   ├── benchmarks/          # Seeded 2DGS, 256px spatial navigation, satellite maritime ports, zero-hint/probe/50K scaling
│   ├── sandbox/             # AST-hardened gradient-free Python sandbox, render budgeter, immutable audit logger
│   ├── models/              # OpenAI, Anthropic, Google Gemini & Fireworks (SSE) adapters + USD pricing & hard kill-switches
│   ├── cli.py               # Thin `splat-space` CLI dispatcher for source checkouts
│   ├── upstream.py          # Pinned upstream scan URLs & SHA-256 verification
│   ├── io_utils.py          # Shared atomic JSON, hashing, and spend-ledger helpers
│   └── runner.py            # Crash-safe, cost-capped multi-turn benchmark runner
├── scripts/
│   ├── run_smoke.py               # $0 mock / live-API connectivity check
│   ├── build_synthetic2d.py / run_synthetic2d.py           # 2DGS placebos & gauge suite
│   ├── build_nav2d.py / run_nav2d.py                       # 256px spatial navigation & topology suite
│   ├── run_synthetic3d.py                                  # Synthetic multi-view 3DGS suite
│   ├── build_ports2d.py / run_ports2d.py                   # 512px Port of Long Beach NAIP satellite 2DGS (offline fit needs `torch`)
│   ├── build_ports2d_scaling.py / run_ports2d_scaling.py   # Zero-hint, blind-probe & N=500..50,000 scaling ladder
│   ├── build_bonsai3d.py / run_bonsai3d.py                 # Real Mip-NeRF 360 Bonsai 3DGS (N=14,913, jittered default)
│   ├── build_industrial3d.py / run_industrial3d.py         # Tanks & Temples Truck & Train 3DGS (N=28,000, no inserted objects)
│   ├── replay_industrial3d.py                              # $0 bit-exact offline Python trace-replay verifier
│   ├── build_webgl_assets.py                               # Compact 16-byte .splat16 + 3.3–5.2 KB diff exporter for WebGL2 viewer
│   └── build_essay.py                                      # Interactive essay generator (HTML + live WebGL2 + Print PDF)
├── tests/                   # Automated unit, security, EWA math, anti-cheat, synthetic scorer, replay & CLI smoke tests
├── CONTRIBUTING.md          # Development, git hooks & sandbox invariants
├── SECURITY.md              # Sandbox threat boundary & isolation recommendations
├── CITATION.cff             # Citation metadata
├── LICENSE                  # MIT License
├── data/                    # Generated datasets & downloaded raw scans (gitignored)
└── outputs/                 # Immutable audit bundles & HTML/PDF reports (gitignored)
```

### Legacy Data & Outputs Directory Map

Archived run directories retain their original folder names for provenance and `--resume` compatibility:

| Suite | CLI / Script | Legacy `outputs/` folders | `data/` folder |
| --- | --- | --- | --- |
| `synthetic2d` | `splat-space run synthetic2d` (`run_synthetic2d.py`) | `m1`, `canaries` | `gs2d_v2` |
| `nav2d` | `splat-space run nav2d` (`run_nav2d.py`) | `m2`, `m2_5` | `gs2d_m2_hd` |
| `synthetic3d` | `splat-space run synthetic3d` (`run_synthetic3d.py`) | `m3_gs3d_v1` | — |
| `ports2d` | `splat-space run ports2d` (`run_ports2d.py`) | `m4_ports_v2`, `m4_ports_v3_t2` | `m4_ports` |
| `scaling` | `splat-space run scaling` (`run_ports2d_scaling.py`) | `phase5a_v2` | `phase5a_scaling` |
| `bonsai` | `splat-space run bonsai` (`run_bonsai3d.py`) | `phase5b_real3d`, `phase5c_multiseed` | `phase5b_real3d` |
| `industrial` | `splat-space run industrial` (`run_industrial3d.py`) | `phase6_industrial` | `phase6_industrial` |

*Frozen scorer provenance:* Do not edit `src/splat_space/gs3d/industrial.py` or `src/splat_space/gs3d/real3d.py`. Their exact source bytes are SHA-256 hashed into `scorer_src_sha` / `harness_config_hash` on every logged real-3DGS run.

---

## Quickstart & Reproducibility

### 1. Install, Run Tests & Verify the `$0` End-to-End Smoke Check

```bash
uv sync --extra models
uv run ruff check . && uv run pytest
uv run splat-space smoke    # $0 mock episode end-to-end (~2 s)
```

*(Data-dependent tests for optional built datasets skip cleanly until their corresponding dataset builder is run; locally with all datasets built, pass `-m "not slow"` for a fast loop. Offline satellite fitters `build_ports2d.py` and `build_ports2d_scaling.py` require PyTorch via `uv sync --extra fit` or `uv run --with torch ...`; `torch` is never available inside the agent sandbox. Note that the 2D port datasets were originally fitted on Apple Silicon MPS and `nav2d` uses seeded stochastic batches, so fresh rebuilds may not be bit-identical to archived snapshots — compare against each dataset's `manifest.json` SHA-256.)*

### 2. Download Real 3DGS Scans & Run a Cost-Capped Sweep

Add provider API keys to `.env` (`cp .env.example .env`; never committed). Note that hard USD caps depend on `PRICING_TABLE` in `src/splat_space/models/pricing.py` (`PRICING_AS_OF = "2026-12-27"`).

**Option A — Mip-NeRF 360 Bonsai (`N = 14,913`, auto-downloaded & SHA-256 verified):**

```bash
uv run splat-space download bonsai
uv run splat-space build bonsai
uv run splat-space run bonsai \
  --models openai:gpt-6.3-astra \
  --max-renders 4 --max-turns 18 --render-size 256 \
  --max-cost-usd 1.50 --max-episode-cost-usd 0.65 \
  --out-dir outputs/phase5b_real3d/openai_astra --resume
```

**Option B — Tanks & Temples Outdoor Truck & Train (`N = 28,000`, zero inserted objects):**

1. Download and SHA-256 verify the pre-trained `.splat` scans (`truck.splat`, `train.splat` — this step prints `[MANUAL]` instructions and exits non-zero until Step 2 places the Tanks & Temples alignment files):
   ```bash
   uv run splat-space download industrial
   ```
2. Download the Tanks & Temples `Truck` ground-truth alignment files (`Truck_trans.txt` and `Truck.json`) from [tanksandtemples.org/download](https://www.tanksandtemples.org/download/) into `data/phase6_industrial/raw/`, then verify all four checksums and build:
   ```bash
   uv run splat-space download industrial --verify-only
   uv run splat-space build industrial
   uv run splat-space run industrial --baselines-only   # $0 oracle + heuristic baselines
   ```

### 3. Replay Official Traces Offline (`$0`, Zero API Keys)

Once `data/phase6_industrial/` is built locally (Step 2B above), download and unpack the MIT-licensed JSON trace bundle (`v0.1.0`, ~3 MB, zero third-party `.npz`/`.splat` binaries) and re-execute every logged agent Python step across all 31 official outdoor 3DGS runs at `$0` with zero API keys:

```bash
curl -fSL https://github.com/perryrjohnson/splat-space-programming/releases/download/v0.1.0/splat-space-traces-v0.1.0.tar.gz \
  | tar -xz
uv run splat-space replay
```

The verifier checks initial-scene SHA-256, final-scene bit-exact SHA-256, PASS/FAIL agreement, and score agreement, exiting non-zero on any mismatch.

### 4. Rebuild the Interactive Essay & PDF (Full Outputs Bundle + Chromium)

Rebuilding the full interactive essay (`outputs/reports/splat_space_flagship_report.html` + `.pdf`) requires the complete multi-suite `outputs/` archive plus a Chromium-based browser (`--browser` or `CHROME_PATH` for PDF export):

```bash
uv run splat-space report --pdf
```

---

## Data Attribution & Licensing

- **Code & JSON traces:** MIT License ([LICENSE](LICENSE)). Third-party non-commercial `.splat` source scans and derived `.npz` binaries are **not** bundled in the MIT repository or trace bundle — rebuild them locally from pinned upstream checksums via `splat-space download` and `splat-space build`. (Derived `.splat16` demo previews hosted on the project's essay page are served strictly for non-commercial research demonstration.)
- **Port of Long Beach aerial imagery:** Public-domain USDA Farm Service Agency (NAIP) orthoimagery accessed via USGS The National Map (~1.27 m/px).
- **Tanks & Temples `Truck` & `Train` captures:** Knapitsch et al. (SIGGRAPH 2017), *Tanks and Temples*, + official FARO alignment `Truck_trans.txt` (non-commercial scientific research / personal experimentation license); pretrained `.splat` web binaries accessed via `huggingface.co/cakewalk/splat-data`.
- **Mip-NeRF 360 `Bonsai` capture:** Barron et al. (CVPR 2022), *Mip-NeRF 360*; pretrained `.splat` web binary accessed via `huggingface.co/datasets/dylanebert/3dgs` for non-commercial research evaluation.
