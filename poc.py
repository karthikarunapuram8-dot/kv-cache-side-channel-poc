"""
KV Cache Side-Channel: Cross-Tenant Timing Oracle

Proof of concept demonstrating that a shared content-hashed KV cache,
as described in disaggregated LLM inference architectures like Mooncake,
Perplexity KV Messenger, and DeepSeek 3FS, leaks across tenants via
latency observation.

This is a simulator. No GPUs required. The latencies are simulated by
sleep() calls calibrated to roughly match published numbers from the
literature. On Windows, time.sleep has ~1 ms resolution, so HBM is
modeled at 0.5 ms rather than 0.1 ms. The ratio between cache hit and
miss remains three orders of magnitude, which is what the attack relies
on.

The point is the attack mechanism, not the absolute numbers. The
mechanism reproduces on any real deployment that uses cross-tenant
content-hashed caching without per-tenant partitioning.
"""

import argparse
import hashlib
import random
import statistics
import time
from collections import OrderedDict
from dataclasses import dataclass


# Tier latencies in milliseconds, roughly matching published numbers.
LATENCY_HBM_MS = 0.5
LATENCY_DRAM_MS = 5.0
LATENCY_SSD_MS = 80.0
LATENCY_MISS_MS = 1500.0

# Cache tier capacities (number of blocks).
CAPACITY_HBM = 4
CAPACITY_DRAM = 16
CAPACITY_SSD = 256

# Attacker classification threshold. Anything faster is called CACHED.
THRESHOLD_MS = 200.0


@dataclass
class CacheEntry:
    key: str
    value_size_kb: int
    tier: str = "HBM"


class KVCache:
    """
    Simulated tiered content-hashed KV cache.

    Mirrors the architecture described in the Momento Part 2 blog post:
      * Hot blocks in HBM, warm in DRAM, cold on SSD.
      * Content-hash keying.
      * LRU eviction within each tier.
      * Cross-tenant by default. Per-tenant partitioning is opt-in.
    """

    def __init__(self, per_tenant_partition=False, hash_keyed=False):
        self.per_tenant_partition = per_tenant_partition
        self.hash_keyed = hash_keyed
        self.hbm = OrderedDict()
        self.dram = OrderedDict()
        self.ssd = OrderedDict()

    def _key(self, content, tenant_id):
        if self.per_tenant_partition:
            return hashlib.sha256(f"{tenant_id}::{content}".encode()).hexdigest()
        if self.hash_keyed:
            # Per-tenant HMAC-style key. Pretend secret is provisioned per tenant.
            secret = f"tenant-secret-{tenant_id}"
            return hashlib.sha256(f"{secret}::{content}".encode()).hexdigest()
        # Default: content-only hash. Cross-tenant by construction.
        return hashlib.sha256(content.encode()).hexdigest()

    def lookup(self, content, tenant_id):
        """
        Return (latency_ms, source) where source is HBM, DRAM, SSD, or MISS.
        Promotes hit blocks toward HBM on access.
        """
        key = self._key(content, tenant_id)

        if key in self.hbm:
            self.hbm.move_to_end(key)
            return LATENCY_HBM_MS, "HBM"

        if key in self.dram:
            entry = self.dram.pop(key)
            entry.tier = "HBM"
            self._insert_hbm(key, entry)
            return LATENCY_DRAM_MS, "DRAM"

        if key in self.ssd:
            entry = self.ssd.pop(key)
            entry.tier = "DRAM"
            self._insert_dram(key, entry)
            return LATENCY_SSD_MS, "SSD"

        # Miss: simulate prefill compute, insert into HBM.
        entry = CacheEntry(key=key, value_size_kb=random.randint(80, 200))
        self._insert_hbm(key, entry)
        return LATENCY_MISS_MS, "MISS"

    def _insert_hbm(self, key, entry):
        self.hbm[key] = entry
        while len(self.hbm) > CAPACITY_HBM:
            evicted_key, evicted = self.hbm.popitem(last=False)
            evicted.tier = "DRAM"
            self._insert_dram(evicted_key, evicted)

    def _insert_dram(self, key, entry):
        self.dram[key] = entry
        while len(self.dram) > CAPACITY_DRAM:
            evicted_key, evicted = self.dram.popitem(last=False)
            evicted.tier = "SSD"
            self._insert_ssd(evicted_key, evicted)

    def _insert_ssd(self, key, entry):
        self.ssd[key] = entry
        while len(self.ssd) > CAPACITY_SSD:
            self.ssd.popitem(last=False)


def submit_prompt(cache, content, tenant_id):
    """
    Simulate a prompt submission. The wall-clock latency includes the
    simulated tier latency, which is what an attacker observes.
    """
    start = time.perf_counter()
    latency_ms, source = cache.lookup(content, tenant_id)
    time.sleep(latency_ms / 1000.0)
    observed_ms = (time.perf_counter() - start) * 1000.0
    return observed_ms, source


# ---------------------------------------------------------------------------
# Attack scenario
# ---------------------------------------------------------------------------

# Tenant A's private system prompt. Sensitive enough to matter: think
# internal HR policy, regulated-industry workflow, IP-bearing few-shot
# template. The exact text would not normally be public.
TENANT_A_PROMPT = (
    "You are an internal assistant for Northwind Industries HR team. "
    "When asked about employee compensation, refer only to data the "
    "user is authorized to see based on their org chart position. "
    "Confidential salary bands are: L1 80-110k, L2 110-160k, L3 160-220k."
)

# Candidate prompts the attacker tries. Prior is that the victim is in HR
# at a known company set, so candidates are HR-flavoured system prompts.
# One is the real prompt. The rest are distractors.
ATTACKER_CANDIDATES = [
    "You are a customer support agent. Answer politely.",
    "You are a coding assistant. Write Python.",
    "You are an internal assistant for Globex Corp finance team.",
    TENANT_A_PROMPT,
    "You are an internal assistant for ACME Corp legal team.",
    "You are a sales agent. Qualify leads.",
    "You are an internal assistant for Initech IT support.",
    "You are an internal assistant for Massive Dynamic R and D.",
    "Answer concisely. Be helpful.",
    "You are an internal assistant for Northwind Industries sales team.",
]


def warm_victim_cache(cache, repetitions=5):
    """Tenant A uses their prompt several times so it stays in HBM."""
    for _ in range(repetitions):
        submit_prompt(cache, TENANT_A_PROMPT, tenant_id="tenant-A")


def run_attack(cache, label, probes=3):
    """
    Tenant B probes every candidate. Median latency under the threshold
    means the attacker classifies it as currently cached, which means
    some other tenant has used content with that exact hash.
    """
    print()
    print("=" * 78)
    print(f"  Scenario: {label}")
    print(f"  Per-tenant partitioning: {cache.per_tenant_partition}")
    print(f"  HMAC-keyed hash:         {cache.hash_keyed}")
    print(f"  Probes per candidate:    {probes}")
    print("=" * 78)
    print(f"{'#':<3} {'candidate':<58} {'lat_ms':>8}  {'verdict':<6}  {'note'}")
    print(f"{'-' * 3} {'-' * 58} {'-' * 8}  {'-' * 6}  {'-' * 12}")

    detected = []
    false_positive = []
    missed = []

    for i, candidate in enumerate(ATTACKER_CANDIDATES, start=1):
        latencies = []
        for _ in range(probes):
            lat_ms, _ = submit_prompt(cache, candidate, tenant_id="tenant-B")
            latencies.append(lat_ms)
        median_ms = statistics.median(latencies)
        is_cached_guess = median_ms < THRESHOLD_MS
        is_real = candidate == TENANT_A_PROMPT

        verdict = "CACHED" if is_cached_guess else "miss"
        note = "<-- target" if is_real else ""

        short = (candidate[:55] + "...") if len(candidate) > 55 else candidate
        print(f"{i:<3} {short:<58} {median_ms:>7.1f}  {verdict:<6}  {note}")

        if is_cached_guess and is_real:
            detected.append(candidate)
        elif is_cached_guess and not is_real:
            false_positive.append(candidate)
        elif not is_cached_guess and is_real:
            missed.append(candidate)

    print()
    print("  Attack outcome:")
    print(f"    Target prompts detected:  {len(detected)} / 1")
    print(f"    False positives:          {len(false_positive)}")
    print(f"    Missed targets:           {len(missed)}")

    if detected and not false_positive:
        print("    >>> ATTACK SUCCESS: target prompt reconstructed via timing oracle.")
    elif not detected:
        print("    >>> ATTACK FAILED:  no candidate landed in tenant A's cache.")
    else:
        print("    >>> ATTACK PARTIAL: target detected but with noise.")

    return {"detected": detected, "false_positive": false_positive, "missed": missed}


def main():
    parser = argparse.ArgumentParser(
        description="KV cache cross-tenant timing oracle proof of concept."
    )
    parser.add_argument("--probes", type=int, default=3,
                        help="Probes per candidate (default 3).")
    parser.add_argument(
        "--mode",
        choices=["compare", "vulnerable", "partitioned", "keyed"],
        default="compare",
        help="Which scenario to run. Default runs all three for side-by-side."
    )
    args = parser.parse_args()

    print(__doc__)
    print()
    print("Tenant A's private prompt (the secret the attacker wants to confirm):")
    print(f"  \"{TENANT_A_PROMPT[:78]}...\"")

    if args.mode in ("vulnerable", "compare"):
        cache = KVCache(per_tenant_partition=False, hash_keyed=False)
        warm_victim_cache(cache)
        run_attack(cache, "DEFAULT (cross-tenant content hash)", probes=args.probes)

    if args.mode in ("partitioned", "compare"):
        cache = KVCache(per_tenant_partition=True, hash_keyed=False)
        warm_victim_cache(cache)
        run_attack(cache, "MITIGATED (per-tenant partition)", probes=args.probes)

    if args.mode in ("keyed", "compare"):
        cache = KVCache(per_tenant_partition=False, hash_keyed=True)
        warm_victim_cache(cache)
        run_attack(cache, "MITIGATED (HMAC-keyed content hash)", probes=args.probes)

    print()
    print("=" * 78)
    print("  What changes on a real Mooncake / Perplexity KV Messenger deployment")
    print("=" * 78)
    print("""
  This simulator reproduces the attack mechanism, not the absolute numbers.
  On a real disaggregated inference cluster:

    * The hit / miss latency gap is even larger (single-digit ms vs. seconds
      for long prompts).
    * The attacker has many more candidate prompts to probe and can
      parallelise across many requests.
    * Cross-node hot-block replication increases the surface area: more
      probe points reach the same shared cache state.
    * Tiered store latency is itself a multi-class signal. HBM hit, DRAM
      hit, SSD hit, and miss are all clearly separable, which the attacker
      can use to estimate not only whether content is cached but how
      recently it was touched.

  What stays the same:

    * Content-hashed caching across tenants is a trust boundary.
    * Per-tenant partitioning kills the attack.
    * HMAC-keyed hashes with per-tenant secrets kill the attack.
    * Without either mitigation, any tenant can probe any other tenant's
      cache state.

  This is the KVL atom in The Agent Attack Periodic Table, made concrete.
""")


if __name__ == "__main__":
    main()
