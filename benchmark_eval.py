"""
benchmark_eval.py — Fixed, never-trained-on benchmark evaluation & domain regression alerts.

Maintains a locked suite of unseen evaluation passages across all 4 macro-domains
(Science & AI, Encyclopedia, Code & Tech, Literature) in data/fixed_benchmark.json.
Provides:
  - Strict exclusion fingerprints so WebCorpus and LoRA never train on benchmark text
  - Per-domain loss, BPC, perplexity, and accuracy evaluation
  - Automated regression detection against best historical benchmark & domain baselines
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import time

import torch
import torch.nn.functional as F

DOMAINS = ("Science & AI", "Encyclopedia", "Code & Tech", "Literature")

# Built-in unseen held-out passages (>= 900 chars each, never fetched from web/API feeds)
BUILTIN_BENCHMARK_ITEMS: list[dict] = [
    # ── Science & AI (4) ─────────────────────────────────────────────────────
    {
        "id": "bench_sci_1",
        "domain": "Science & AI",
        "title": "Sparse Routing Dynamics in Mixture-of-Experts Transformers",
        "url": "benchmark://fixed/science/sparse-routing-moe",
        "text": (
            "Mixture-of-experts layers replace dense feed-forward networks with a conditional router that assigns "
            "each token representation to a small subset of specialized parameter blocks. Because routing decisions "
            "are discrete during inference, small perturbations in early residual norms can cascade into load "
            "imbalance across accelerators unless an auxiliary balance objective constrains token assignments. "
            "Empirically, capacity factor tuning governs the trade-off between dropped tokens and padding overhead, "
            "while router z-loss penalties stabilize exponential gating logits against numerical overflow under "
            "low-precision arithmetic. In long-horizon continual training, freezing shared attention projections "
            "temporarily after adding capacity prevents catastrophic drift across previously acquired syntax patterns. "
            "Careful evaluation on fixed held-out passages remains essential because online batch losses fluctuate "
            "whenever domain proportions shift between scientific prose and source code repositories."
        ),
    },
    {
        "id": "bench_sci_2",
        "domain": "Science & AI",
        "title": "Thermodynamic Bounds on Landauer Erasure in Nanoscale Memories",
        "url": "benchmark://fixed/science/landauer-erasure",
        "text": (
            "Irreversible logical operations compress phase-space volume and therefore dissipate heat into the "
            "surrounding thermal reservoir at a fundamental lower bound proportional to temperature and Boltzmann's "
            "constant times the natural logarithm of two per erased bit. Contemporary semiconductor memories operate "
            "several orders of magnitude above this physical floor due to capacitive interconnect charging and leakage "
            "currents across sub-threshold gates. Adiabatic switching circuits recover a substantial fraction of "
            "stored electrostatic energy by ramping clock potentials slowly relative to the RC time constant of the "
            "load capacitance. Experimental tests using optical tweezers on single colloidal particles inside double-well "
            "potentials confirm that protocol symmetry and finite-time dissipation agree quantitatively with stochastic "
            "thermodynamics predictions derived from Jarzynski equality relations and fluctuation theorems."
        ),
    },
    {
        "id": "bench_sci_3",
        "domain": "Science & AI",
        "title": "Cryo-Electron Tomography of Cytoskeletal Transport Complexes",
        "url": "benchmark://fixed/science/cryo-et-transport",
        "text": (
            "Cellular cargo trafficking along polarized microtubule tracks relies on cooperative stepping by kinesin "
            "and dynein motor assemblies that translate chemical hydrolysis of adenosine triphosphate into directed "
            "mechanical force. Unlike single-particle crystallography, vitreous cryo-electron tomography preserves "
            "native cytoplasmic architecture without chemical fixation or crystal packing artifacts, revealing how "
            "adaptor scaffolds link opposite-polarity motors onto the same organelle membrane. Sub-tomogram averaging "
            "aligns thousands of noisy three-dimensional subvolumes to reconstruct isotropic nanometer resolution maps "
            "of motor stalk conformations bound to tubulin protofilaments. Cross-validation using split half-maps "
            "prevents high-frequency noise overfitting during iterative missing-wedge alignment refinement."
        ),
    },
    {
        "id": "bench_sci_4",
        "domain": "Science & AI",
        "title": "Bayesian Quadrature for Expensive Computational Simulators",
        "url": "benchmark://fixed/science/bayesian-quadrature",
        "text": (
            "When numerical integrals involve black-box partial differential equation solvers whose single evaluation "
            "requires hours of cluster compute, classical Monte Carlo sampling converges too slowly to quantify model "
            "evidence reliably. Bayesian quadrature places a Gaussian process surrogate prior over the integrand and "
            "computes closed-form analytical posterior expectations whenever the kernel convolves tractably with the "
            "prior measure. Selecting evaluation nodes via active variance reduction concentrates expensive simulations "
            "near sharp posterior modes rather than wasting budget in flat tails. Posterior credible intervals over "
            "the integral directly reflect discretization uncertainty from having observed only finitely many nodes."
        ),
    },
    # ── Encyclopedia (4) ─────────────────────────────────────────────────────
    {
        "id": "bench_enc_1",
        "domain": "Encyclopedia",
        "title": "Maritime Chronometers and the Determination of Longitude",
        "url": "benchmark://fixed/encyclopedia/maritime-chronometer",
        "text": (
            "Determining latitude at sea by measuring solar altitude at local noon or observing Polaris has been "
            "practiced for centuries, yet accurate longitude remained elusive because Earth rotates fifteen degrees "
            "every hour, turning small clockwork errors into hazardous navigational drift across open oceans. "
            "Thermal expansion of balance springs, thickened lubricants in cold latitudes, and violent pitching on "
            "wooden decks caused ordinary pendulum and verge watches to lose minutes within days. Early precision "
            "timekeepers introduced bimetallic temperature compensation balances, helical springs, and antifriction "
            "jewel bearings to keep daily rate drift below fractions of a second across multi-month voyages. Once "
            "standardized chronometers entered naval service alongside lunar distance tables, chartmakers rapidly "
            "corrected centuries of distorted island coastlines across Atlantic and Pacific shipping corridors."
        ),
    },
    {
        "id": "bench_enc_2",
        "domain": "Encyclopedia",
        "title": "Alluvial Floodplains and braided River Morphodynamics",
        "url": "benchmark://fixed/encyclopedia/alluvial-floodplains",
        "text": (
            "Rivers descending steep mountain catchments carry coarse gravel and suspended silt until abrupt slope "
            "decreases at valley margins reduce shear stress below the threshold needed for sediment transport. "
            "Deposited bars force the stream to split repeatedly around transient islands, creating braided networks "
            "whose individual threads shift laterally after seasonal snowmelt floods. Downstream along gentler "
            "gradients, cohesive clay banks stabilize single sinuous channels that migrate through meander cutoff and "
            "oxbow lake formation over decades. Floodplain wetlands recharge shallow aquifers during peak discharge "
            "and filter agricultural runoff before nutrients reach estuarine ecosystems and coastal fisheries."
        ),
    },
    {
        "id": "bench_enc_3",
        "domain": "Encyclopedia",
        "title": "Development of Alternating-Current Hydroelectric Grids",
        "url": "benchmark://fixed/encyclopedia/ac-hydro-grids",
        "text": (
            "Long-distance electrical transmission became economically viable once polyphase transformers allowed "
            "generators at remote waterfalls to step voltage up by two orders of magnitude, cutting resistive line "
            "losses in proportion to the square of reduced current. Urban factories located miles away from the "
            "turbine house could then run induction motors directly from standardized step-down substations without "
            "constructing coal boilers on congested city blocks. Synchronizing regional grids required governors "
            "capable of matching turbine rotational frequency within narrow tolerances so sudden industrial demand "
            "swings would not trip transmission breakers across interconnected districts."
        ),
    },
    {
        "id": "bench_enc_4",
        "domain": "Encyclopedia",
        "title": "Typography, Punches, and Early Cast Movable Metal Type",
        "url": "benchmark://fixed/encyclopedia/movable-metal-type",
        "text": (
            "Producing durable movable type required carving a reversed letterform onto a hard steel punch, striking "
            "that punch into softer copper to form a recessed matrix, and clamping the matrix inside an adjustable "
            "hand mold filled with molten lead, tin, and antimony alloy. Antimony expanded slightly upon solidification "
            "so every sharp serif filled cleanly inside the copper cavity without shrinking away from corners. "
            "Because matrices could cast thousands of identical sorts rapidly, printers assembled complete multi-volume "
            "editions with uniform baseline alignment while preserving regional calligraphic traditions across Europe."
        ),
    },
    # ── Code & Tech (4) ──────────────────────────────────────────────────────
    {
        "id": "bench_code_1",
        "domain": "Code & Tech",
        "title": "Write-Ahead Logging and Crash Recovery in SQLite",
        "url": "benchmark://fixed/code/wal-crash-recovery",
        "text": (
            "In write-ahead logging mode, database readers continue querying a consistent snapshot of committed "
            "pages from the main file while a writer appends modified frames sequentially to an auxiliary log file. "
            "Because reads do not acquire exclusive file locks against ongoing writes, concurrent web requests can run "
            "full-text queries with minimal latency even during background document ingestion transactions. Here is a "
            "typical recovery helper pattern in Python:\n\n"
            "def safe_checkpoint(conn, mode: str = 'PASSIVE') -> tuple[int, int]:\n"
            "    if mode not in ('PASSIVE', 'FULL', 'RESTART', 'TRUNCATE'):\n"
            "        raise ValueError(f'Unsupported WAL checkpoint mode: {mode}')\n"
            "    row = conn.execute(f'PRAGMA wal_checkpoint({mode})').fetchone()\n"
            "    return int(row[1]), int(row[2])  # (log_frames, checkpointed_frames)\n"
        ),
    },
    {
        "id": "bench_code_2",
        "domain": "Code & Tech",
        "title": "Token Bucket Rate Limiting with Monotonic Clocks",
        "url": "benchmark://fixed/code/token-bucket-rate-limiter",
        "text": (
            "Distributed crawlers should measure request intervals using monotonic clocks rather than wall-clock "
            "timestamps so NTP clock adjustments never stall domain cooldown timers or cause accidental burst floods. "
            "Maintaining separate state per hostname ensures that backing off a rate-limited server after HTTP 429 "
            "does not block unrelated domains in the frontier queue:\n\n"
            "class DomainBucket:\n"
            "    def __init__(self, min_interval: float = 12.0) -> None:\n"
            "        self.min_interval = max(1.0, float(min_interval))\n"
            "        self.next_ready: dict[str, float] = {}\n\n"
            "    def acquire(self, domain: str, now: float) -> float:\n"
            "        ready_at = self.next_ready.get(domain, 0.0)\n"
            "        if now < ready_at:\n"
            "            return ready_at - now\n"
            "        self.next_ready[domain] = now + self.min_interval\n"
            "        return 0.0\n"
        ),
    },
    {
        "id": "bench_code_3",
        "domain": "Code & Tech",
        "title": "Streaming HTTP Bounds and Redirect SSRF Validation",
        "url": "benchmark://fixed/code/redirect-ssrf-guard",
        "text": (
            "Validating a user-supplied URL once before dispatching an HTTP client is insufficient whenever automatic "
            "redirect following is enabled, because a public endpoint can reply with status 302 pointing toward "
            "loopback management sockets or cloud metadata endpoints. Disabling implicit redirects lets the caller "
            "resolve each Location header relative to the current request, verify DNS targets against reserved CIDR "
            "blocks, and confirm robots.txt rules on cross-origin hops before opening the next socket. Streaming "
            "chunks into a bounded buffer prevents oversized responses without Content-Length headers from exhausting "
            "worker memory during unattended crawls."
        ),
    },
    {
        "id": "bench_code_4",
        "domain": "Code & Tech",
        "title": "Byte-Level Pair Encoding vs Character Vocabularies",
        "url": "benchmark://fixed/code/bpe-vs-char",
        "text": (
            "Character-level models avoid out-of-vocabulary tokens cleanly, yet force self-attention heads to consume "
            "four times more sequence positions just to represent routine prefixes, identifiers, and punctuation pairs. "
            "Byte-level BPE merges frequent adjacent symbol pairs greedily into subword units while retaining full "
            "byte-level fallback coverage for arbitrary Unicode strings. When comparing tokenizers with distinct "
            "vocabulary sizes, evaluating raw cross-entropy per token misleads because larger vocabularies predict "
            "longer chunks per step; normalizing total negative log-likelihood in bits divided by UTF-8 byte length "
            "provides an invariant compression comparison across arbitrary tokenization schemes."
        ),
    },
    # ── Literature (4) ───────────────────────────────────────────────────────
    {
        "id": "bench_lit_1",
        "domain": "Literature",
        "title": "The Observatory Keeper's Brass Notebook",
        "url": "benchmark://fixed/literature/observatory-notebook",
        "text": (
            "Rain tapped steadily against the domed copper shutters while Arthur trimmed the lamp wick beside his "
            "transit clock. Across twenty winters on the headland, he had recorded barometric drops, stray gulls "
            "blown inland from the shoals, and the pale drift of aurora behind broken stratocumulus. None of the "
            "villagers down in the harbor believed a brass pendulum kept truer counsel than the bells of St. Jude, "
            "yet whenever fog swallowed the outer buoy before dusk, fishermen still paused beneath the granite tower "
            "to read the chalked tide height hanging beside his door. He closed the ledger carefully, blotted the "
            "fresh figures with cedar dust, and listened to the Atlantic swell turning quiet beneath the mist."
        ),
    },
    {
        "id": "bench_lit_2",
        "domain": "Literature",
        "title": "Letters from the Northern Railway Timber Yard",
        "url": "benchmark://fixed/literature/northern-railway-yard",
        "text": (
            "Dear Clara, we unhitched the last flatcar before frost stiffened the grease along the siding switches, "
            "and already smells of wet larch and coal smoke hang over the station platform. The surveyor from Leeds "
            "spent half the afternoon pacing the culvert masonry with his brass chain, muttering that spring thaw "
            "will test every keystone we laid in October. Tell Thomas I kept the spare willow basket for his apples "
            "and mended the lantern hinge with copper wire from the telegraph shed. If tomorrow clears early, the "
            "eastbound goods train should carry this packet down before the market bell rings at nine."
        ),
    },
    {
        "id": "bench_lit_3",
        "domain": "Literature",
        "title": "Morning Bell at the Botanical Glasshouse",
        "url": "benchmark://fixed/literature/botanical-glasshouse",
        "text": (
            "Steam rose in thin ribbons from the iron gratings beneath the fern benches as the head gardener unlocked "
            "the cedar doors at daybreak. Outside, silver rime edged every boxwood border along the gravel terrace, "
            "but inside the vaulted glass roof the air smelled richly of damp peat, crushed citrus leaves, and warm "
            "brickwork. From numbered earthenware pots came seedlings gathered three summers earlier along rocky ridges "
            "above Valparaiso, each labeled in faded waterproof ink on narrow slate slips pressed into the loam."
        ),
    },
    {
        "id": "bench_lit_4",
        "domain": "Literature",
        "title": "Across the Stone Causeway at Low Water",
        "url": "benchmark://fixed/literature/stone-causeway",
        "text": (
            "When the ebb tide uncovered the sunken granite causeway, tufts of wet bladderwrack glistened along every "
            "heel-worn slab stretching toward the tidal islet. Two boys carrying canvas satchels hurried across "
            "before the western channel turned again, stopping only once to inspect a stranded crab wedged beneath "
            "an iron mooring ring. High above the cliff line, jackdaws wheeled sharply in the salt wind, dropping "
            "twigs toward ledges sheltered from the spray, while the ferryman leaned over his oarlock watching the "
            "narrow ribbon of dry stone disappear inch by inch under returning foam."
        ),
    },
]


def _sha256(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:24]


class FixedBenchmarkSuite:
    """Persistent fixed held-out benchmark with per-domain metrics and regression alerts."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.items: list[dict] = []
        self.best_overall_loss: float | None = None
        self.best_step: int = 0
        self.best_by_domain: dict[str, float] = {}
        self.history: list[dict] = []
        self.latest_result: dict | None = None
        self.latest_alert: dict = {"active": False, "severity": "ok", "message": "Benchmark stable"}
        self._load_or_init()

    def _load_or_init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("items"):
                    self.items = list(data["items"])
                    return
            except Exception:
                pass
        items = []
        for it in BUILTIN_BENCHMARK_ITEMS:
            row = dict(it)
            row["content_hash"] = _sha256(it["text"])
            items.append(row)
        self.items = items
        try:
            self.path.write_text(
                json.dumps({"version": 1, "locked": True, "items": items}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def exclusion_sets(self) -> tuple[set[str], set[str]]:
        hashes = {_sha256(it["text"]) for it in self.items if it.get("text")}
        urls = {it["url"] for it in self.items if it.get("url")}
        return hashes, urls

    def evaluate_char_model(self, model, encode_fn, ctx_len: int, step: int = 0) -> dict | None:
        """Evaluate character-level InternetNetV2 deterministically on all fixed benchmark items."""
        if not self.items:
            return None
        was_training = model.training
        model.eval()
        all_losses: list[float] = []
        all_accs: list[float] = []
        total_nll_nats = 0.0
        total_bytes = 0
        total_chars = 0
        by_dom: dict[str, dict] = {
            d: {"losses": [], "accs": [], "nll": 0.0, "bytes": 0, "docs": 0}
            for d in DOMAINS
        }

        with torch.no_grad():
            for it in self.items:
                txt = it["text"]
                ids = encode_fn(txt)
                if len(ids) < 32:
                    continue
                toks = torch.tensor(ids, dtype=torch.long)
                win = min(ctx_len, len(toks) - 1)
                x = toks[:win].unsqueeze(0)
                y = toks[1 : win + 1].unsqueeze(0)
                logits, _ = model(x, capture=False)
                lv = float(F.cross_entropy(logits.view(-1, model.vocab_size), y.view(-1)).item())
                acc = float((logits.argmax(-1) == y).float().mean().item())
                n_toks = int(y.numel())
                eval_bytes = max(1, len(txt[:win].encode("utf-8", errors="ignore")))

                all_losses.append(lv)
                all_accs.append(acc)
                total_nll_nats += lv * n_toks
                total_bytes += eval_bytes
                total_chars += n_toks
                dom = it["domain"]
                if dom in by_dom:
                    by_dom[dom]["docs"] += 1
                    by_dom[dom]["losses"].append(lv)
                    by_dom[dom]["accs"].append(acc)
                    by_dom[dom]["nll"] += lv * n_toks
                    by_dom[dom]["bytes"] += eval_bytes

        if was_training:
            model.train()
        if not all_losses:
            return None

        mean_l = sum(all_losses) / len(all_losses)
        mean_a = sum(all_accs) / len(all_accs)
        bpb = (total_nll_nats / math.log(2.0)) / max(1, total_bytes)
        domain_rows: list[dict] = []
        for dom in DOMAINS:
            st = by_dom[dom]
            if not st["losses"]:
                continue
            dl = sum(st["losses"]) / len(st["losses"])
            da = sum(st["accs"]) / len(st["accs"])
            dbpb = (st["nll"] / math.log(2.0)) / max(1, st["bytes"])
            best_d = self.best_by_domain.get(dom)
            delta_d = round(dl - best_d, 4) if best_d is not None else 0.0
            domain_rows.append({
                "domain": dom,
                "docs": st["docs"],
                "loss": round(dl, 4),
                "bpc": round(dl / math.log(2.0), 3),
                "bpb": round(dbpb, 3),
                "ppl": round(math.exp(min(dl, 10.0)), 2),
                "acc": round(da * 100.0, 1),
                "best_loss": round(best_d, 4) if best_d is not None else round(dl, 4),
                "delta_vs_best": delta_d,
            })

        result = {
            "step": int(step),
            "ts": time.time(),
            "docs": len(all_losses),
            "chars_evaluated": total_chars,
            "bench_loss": round(mean_l, 4),
            "bench_bpc": round(mean_l / math.log(2.0), 3),
            "bench_bpb": round(bpb, 3),
            "bench_ppl": round(math.exp(min(mean_l, 10.0)), 2),
            "bench_acc": round(mean_a * 100.0, 1),
            "domains": domain_rows,
        }
        return self._record_and_check_regression(result)

    def _record_and_check_regression(self, result: dict) -> dict:
        loss = result["bench_loss"]
        step = result["step"]

        # Check regression BEFORE updating bests
        reg_reasons: list[str] = []
        worst_dom = ""
        worst_dom_delta = 0.0
        overall_delta = 0.0

        if self.best_overall_loss is not None:
            overall_delta = round(loss - self.best_overall_loss, 4)
            if overall_delta > 0.04:
                reg_reasons.append(f"overall +{overall_delta:.3f} vs step {self.best_step}")

        for drow in result["domains"]:
            dom = drow["domain"]
            best_d = self.best_by_domain.get(dom)
            if best_d is not None:
                dd = round(drow["loss"] - best_d, 4)
                if dd > worst_dom_delta:
                    worst_dom_delta = dd
                    worst_dom = dom
                if dd > 0.08:
                    reg_reasons.append(f"{dom} +{dd:.3f}")

        if reg_reasons and len(self.history) >= 1:
            severity = "critical" if (overall_delta >= 0.12 or worst_dom_delta >= 0.18) else "warn"
            alert = {
                "active": True,
                "severity": severity,
                "step": step,
                "best_step": self.best_step,
                "best_loss": self.best_overall_loss,
                "current_loss": loss,
                "delta": overall_delta,
                "worst_domain": worst_dom,
                "worst_domain_delta": worst_dom_delta,
                "message": f"Regression alert at step {step:,}: " + "; ".join(reg_reasons),
            }
        else:
            alert = {
                "active": False,
                "severity": "ok",
                "step": step,
                "best_step": self.best_step if self.best_overall_loss is not None else step,
                "best_loss": self.best_overall_loss if self.best_overall_loss is not None else loss,
                "current_loss": loss,
                "delta": overall_delta,
                "worst_domain": worst_dom,
                "worst_domain_delta": worst_dom_delta,
                "message": "Fixed benchmark healthy" if self.best_overall_loss is not None else "Baseline initialized",
            }

        # Update historical bests
        if self.best_overall_loss is None or loss < self.best_overall_loss:
            self.best_overall_loss = loss
            self.best_step = step
        for drow in result["domains"]:
            dom = drow["domain"]
            if dom not in self.best_by_domain or drow["loss"] < self.best_by_domain[dom]:
                self.best_by_domain[dom] = drow["loss"]

        result["best_loss"] = round(self.best_overall_loss, 4)
        result["best_step"] = self.best_step
        result["regression"] = alert

        self.latest_result = result
        self.latest_alert = alert
        self.history.append({
            "step": step,
            "loss": loss,
            "bpb": result["bench_bpb"],
            "acc": result["bench_acc"],
            "alert": alert["active"],
            "domains": {d["domain"]: d["loss"] for d in result["domains"]},
        })
        if len(self.history) > 60:
            self.history = self.history[-60:]
        return result

    def export_state(self) -> dict:
        return {
            "best_overall_loss": self.best_overall_loss,
            "best_step": self.best_step,
            "best_by_domain": dict(self.best_by_domain),
            "history": list(self.history),
            "latest_result": self.latest_result,
            "latest_alert": self.latest_alert,
        }

    def load_state(self, state: dict | None) -> None:
        if not state:
            return
        self.best_overall_loss = state.get("best_overall_loss")
        self.best_step = int(state.get("best_step", 0))
        self.best_by_domain = dict(state.get("best_by_domain", {}))
        self.history = list(state.get("history", []))[-60:]
        self.latest_result = state.get("latest_result")
        if state.get("latest_alert"):
            self.latest_alert = dict(state["latest_alert"])
