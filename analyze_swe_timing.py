#!/usr/bin/env python3

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    if not ordered:
        return {"n": 0}

    def nearest_rank(quantile: float) -> float:
        return ordered[
            min(len(ordered) - 1, max(0, math.ceil(quantile * len(ordered)) - 1))
        ]

    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "variance": statistics.variance(values) if len(values) > 1 else 0.0,
        "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "p50": nearest_rank(0.5),
        "p90": nearest_rank(0.9),
    }


def linear_fit(xs: list[float], ys: list[float]) -> dict[str, float]:
    x_mean = statistics.fmean(xs)
    y_mean = statistics.fmean(ys)
    sxx = sum((x - x_mean) ** 2 for x in xs)
    sxy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    slope = sxy / sxx if sxx else 0.0
    intercept = y_mean - slope * x_mean
    predicted = [intercept + slope * x for x in xs]
    sst = sum((y - y_mean) ** 2 for y in ys)
    sse = sum((y - pred) ** 2 for y, pred in zip(ys, predicted, strict=True))
    correlation = (
        sxy / math.sqrt(sxx * sum((y - y_mean) ** 2 for y in ys))
        if sxx and sst
        else 0.0
    )
    return {
        "slope_ms_per_1k_tokens": slope * 1000,
        "intercept_ms": intercept,
        "r_squared": 1 - sse / sst if sst else 0.0,
        "pearson_r": correlation,
    }


def prompt_bin(tokens: int) -> str:
    bounds = [10_000, 12_000, 16_000, 24_000, 40_000, 64_000]
    low = 0
    for high in bounds:
        if tokens < high:
            return f"{low // 1000:02d}-{high // 1000:02d}k"
        low = high
    return "64k+"


def concurrency_bin(concurrency: float) -> str:
    if concurrency < 4:
        return "1-3"
    if concurrency < 8:
        return "4-7"
    if concurrency < 16:
        return "8-15"
    if concurrency < 24:
        return "16-23"
    if concurrency < 32:
        return "24-31"
    return "32+"


def cache_hit_bin(ratio: float) -> str:
    if ratio == 0:
        return "0%"
    if ratio < 0.25:
        return "(0,25%)"
    if ratio < 0.5:
        return "[25,50%)"
    if ratio < 0.75:
        return "[50,75%)"
    if ratio < 1:
        return "[75,100%)"
    return "100%"


def analyze(trajectory_dir: Path, session_start_ns: int) -> dict:
    sessions: set[int] = set()
    session_totals: dict[int, float] = {}
    session_tails: dict[int, list[float]] = defaultdict(list)
    requests: dict[tuple[int, str], dict] = {}
    for path in trajectory_dir.glob("*.jsonl"):
        with path.open() as handle:
            for line in handle:
                record = json.loads(line)
                session = record.get("session_timing") or {}
                started = session.get("session_started_at_ns")
                if not isinstance(started, int) or started < session_start_ns:
                    continue
                sessions.add(started)
                total_ms = session.get("session_total_ms")
                if isinstance(total_ms, int | float):
                    session_totals[started] = float(total_ms)
                tail_ms = session.get("session_tail_after_last_response_ms")
                if isinstance(tail_ms, int | float):
                    session_tails[started].append(float(tail_ms))
                for timing in record.get("request_timings") or []:
                    interaction_id = timing.get("interaction_id")
                    if interaction_id:
                        requests[(started, str(interaction_id))] = timing

    all_generations: list[dict] = []
    generations: list[dict] = []
    all_generations_by_session: dict[int, list[dict]] = defaultdict(list)
    generations_by_session: dict[int, list[tuple[dict, dict]]] = defaultdict(list)
    timings_by_session: dict[int, list[dict]] = defaultdict(list)
    for (started, _), timing in requests.items():
        timings_by_session[started].append(timing)
        for generation in timing.get("vllm_requests") or []:
            if not isinstance(generation, dict):
                continue
            all_generations.append(generation)
            all_generations_by_session[started].append(generation)
            if all(
                isinstance(generation.get(key), int | float)
                for key in (
                    "prompt_tokens",
                    "completion_tokens",
                    "time_to_first_token_ms",
                    "prefill_time_ms",
                    "decode_time_ms",
                    "client_http_finished_at_ns",
                )
            ):
                generations.append(generation)
                generations_by_session[started].append((timing, generation))

    prefill_groups: dict[str, list[float]] = defaultdict(list)
    for generation in generations:
        prefill_groups[prompt_bin(int(generation["prompt_tokens"]))].append(
            float(generation["prefill_time_ms"])
        )

    intervals_by_server: dict[str, list[tuple[float, float, dict]]] = defaultdict(list)
    for generation in generations:
        server = generation.get("server_addr")
        started_ns = generation.get("client_http_started_at_ns")
        ttft_ms = generation.get("time_to_first_token_ms")
        decode_ms = float(generation["decode_time_ms"])
        if (
            not isinstance(server, str)
            or not isinstance(started_ns, int)
            or not isinstance(ttft_ms, int | float)
            or isinstance(ttft_ms, bool)
        ):
            continue
        decode_start_ms = started_ns / 1e6 + float(ttft_ms)
        decode_end_ms = decode_start_ms + decode_ms
        intervals_by_server[server].append((decode_start_ms, decode_end_ms, generation))

    decode_groups: dict[str, list[float]] = defaultdict(list)
    concurrency_values: list[float] = []
    for intervals in intervals_by_server.values():
        for start, end, generation in intervals:
            duration = end - start
            if duration <= 0:
                continue
            active_time = 0.0
            for other_start, other_end, _ in intervals:
                active_time += max(0.0, min(end, other_end) - max(start, other_start))
            average_batch = active_time / duration
            output_intervals = int(generation["completion_tokens"]) - 1
            if output_intervals <= 0:
                continue
            tpot_ms = float(generation["decode_time_ms"]) / output_intervals
            concurrency_values.append(average_batch)
            decode_groups[concurrency_bin(average_batch)].append(tpot_ms)

    prompt_tokens = [float(item["prompt_tokens"]) for item in generations]
    prefill_times = [float(item["prefill_time_ms"]) for item in generations]
    completion_tokens = [float(item["completion_tokens"]) for item in generations]
    ttfts = [float(item["time_to_first_token_ms"]) for item in generations]
    tpots = [
        float(item["decode_time_ms"]) / (int(item["completion_tokens"]) - 1)
        for item in generations
        if int(item["completion_tokens"]) > 1
    ]

    cache_generations = [
        item
        for item in all_generations
        if isinstance(item.get("prompt_tokens"), int | float)
        and not isinstance(item.get("prompt_tokens"), bool)
        if isinstance(item.get("cached_prompt_tokens"), int)
        and not isinstance(item.get("cached_prompt_tokens"), bool)
        and 0 <= int(item["cached_prompt_tokens"]) <= int(item["prompt_tokens"])
        and int(item["prompt_tokens"]) > 0
    ]
    cached_prompt_tokens = [
        float(item["cached_prompt_tokens"]) for item in cache_generations
    ]
    computed_prompt_tokens = [
        float(item["prompt_tokens"]) - float(item["cached_prompt_tokens"])
        for item in cache_generations
    ]
    cache_hit_ratios = [
        float(item["cached_prompt_tokens"]) / float(item["prompt_tokens"])
        for item in cache_generations
    ]
    cache_hit_bin_order = (
        "0%",
        "(0,25%)",
        "[25,50%)",
        "[50,75%)",
        "[75,100%)",
        "100%",
    )
    cache_hit_ttfts: dict[str, list[float]] = defaultdict(list)
    cache_hit_prefills: dict[str, list[float]] = defaultdict(list)
    computed_prefill_groups: dict[str, list[float]] = defaultdict(list)
    for item, computed_tokens, hit_ratio in zip(
        cache_generations,
        computed_prompt_tokens,
        cache_hit_ratios,
        strict=True,
    ):
        group = cache_hit_bin(hit_ratio)
        ttft = item.get("time_to_first_token_ms")
        if isinstance(ttft, int | float):
            cache_hit_ttfts[group].append(float(ttft))
        prefill = item.get("prefill_time_ms")
        if isinstance(prefill, int | float):
            cache_hit_prefills[group].append(float(prefill))
            computed_prefill_groups[prompt_bin(int(computed_tokens))].append(
                float(prefill)
            )

    observed_session_ms: list[float] = []
    predicted_model_ms: list[float] = []
    engine_total_ms: list[float] = []
    client_http_ms: list[float] = []
    startup_ms: list[float] = []
    inter_turn_ms: list[float] = []
    final_tail_ms: list[float] = []
    interactions_per_session: list[float] = []
    vllm_requests_per_session: list[float] = []
    accounted_ms: list[float] = []
    crosscheck_observed_session_ms: list[float] = []
    complete_timing_sessions = 0
    for started, observed in session_totals.items():
        rows = generations_by_session.get(started, [])
        timings = timings_by_session.get(started, [])
        timings_by_id = {
            str(timing["interaction_id"]): timing
            for timing in timings
            if timing.get("interaction_id")
        }

        def inter_turn_gap(timing: dict) -> float:
            parent_id = timing.get("parent_interaction_id")
            if not parent_id:
                return 0.0
            parent = timings_by_id.get(str(parent_id))
            started_ns = timing.get("proxy_request_started_at_ns")
            parent_finished_ns = (
                parent.get("proxy_request_finished_at_ns") if parent else None
            )
            if isinstance(started_ns, int) and isinstance(parent_finished_ns, int):
                return max(0.0, (started_ns - parent_finished_ns) / 1e6)
            value = timing.get("tool_or_sandbox_gap_before_request_ms")
            return float(value) if isinstance(value, int | float) else 0.0

        model = sum(
            float(generation["time_to_first_token_ms"])
            + float(generation["decode_time_ms"])
            for _, generation in rows
        )
        engine = sum(float(timing.get("engine_total_ms") or 0) for timing in timings)
        http = sum(
            float(generation.get("client_http_total_ms") or 0)
            for generation in all_generations_by_session[started]
        )
        startups = [
            float(timing["session_startup_before_first_request_ms"])
            for timing in timings
            if isinstance(
                timing.get("session_startup_before_first_request_ms"), int | float
            )
        ]
        startup = min(startups, default=0.0)
        inter_turn = sum(inter_turn_gap(timing) for timing in timings)
        tail = min(session_tails.get(started) or [0.0])
        observed_session_ms.append(observed)
        startup_ms.append(startup)
        inter_turn_ms.append(inter_turn)
        final_tail_ms.append(tail)
        interactions_per_session.append(float(len(timings)))
        vllm_requests_per_session.append(
            float(len(all_generations_by_session[started]))
        )
        session_generation_count = len(all_generations_by_session[started])
        complete_crosscheck = (
            session_generation_count > 0
            and len(rows) == session_generation_count
            and all(
                isinstance(timing.get("engine_total_ms"), int | float)
                and not isinstance(timing.get("engine_total_ms"), bool)
                for timing in timings
            )
            and all(
                isinstance(generation.get("client_http_total_ms"), int | float)
                and not isinstance(generation.get("client_http_total_ms"), bool)
                for generation in all_generations_by_session[started]
            )
        )
        if complete_crosscheck:
            complete_timing_sessions += 1
            predicted_model_ms.append(model)
            engine_total_ms.append(engine)
            client_http_ms.append(http)
            accounted_ms.append(model + startup + inter_turn + tail)
            crosscheck_observed_session_ms.append(observed)
    total_cache_prompt_tokens = sum(
        float(item["prompt_tokens"]) for item in cache_generations
    )
    total_cached_prompt_tokens = sum(cached_prompt_tokens)
    cache_prefill_pairs = [
        (
            float(item["prompt_tokens"]) - float(item["cached_prompt_tokens"]),
            float(item["prefill_time_ms"]),
        )
        for item in cache_generations
        if isinstance(item.get("prefill_time_ms"), int | float)
    ]
    accounted_ratios = [
        accounted / observed
        for accounted, observed in zip(
            accounted_ms, crosscheck_observed_session_ms, strict=True
        )
        if observed > 0
    ]
    result = {
        "sessions": len(sessions),
        "unique_interactions": len(requests),
        "vllm_requests": len(all_generations),
        "timed_vllm_requests": len(generations),
        "servers": len(intervals_by_server),
        "prompt_token_range": (
            [min(prompt_tokens), max(prompt_tokens)] if prompt_tokens else None
        ),
        "prefill_fit": (
            linear_fit(prompt_tokens, prefill_times)
            if len(prompt_tokens) >= 2
            else None
        ),
        "prefill_by_prompt_tokens": {
            key: summarize(values) for key, values in sorted(prefill_groups.items())
        },
        "estimated_decode_concurrency_range": (
            [min(concurrency_values), max(concurrency_values)]
            if concurrency_values
            else None
        ),
        "decode_tpot_ms_by_estimated_concurrency": {
            key: summarize(values) for key, values in sorted(decode_groups.items())
        },
        "prefix_cache": {
            "requests_with_cache_metrics": len(cache_generations),
            "request_coverage": (
                len(cache_generations) / len(all_generations)
                if all_generations
                else 0.0
            ),
            "total_prompt_tokens": int(total_cache_prompt_tokens),
            "total_cached_prompt_tokens": int(total_cached_prompt_tokens),
            "total_computed_prompt_tokens": int(
                total_cache_prompt_tokens - total_cached_prompt_tokens
            ),
            "token_weighted_hit_ratio": (
                total_cached_prompt_tokens / total_cache_prompt_tokens
                if total_cache_prompt_tokens
                else None
            ),
            "per_request_hit_ratio": summarize(cache_hit_ratios),
            "cached_prompt_tokens_per_request": summarize(cached_prompt_tokens),
            "computed_prompt_tokens_per_request": summarize(computed_prompt_tokens),
            "prefill_fit_by_computed_prompt_tokens": (
                linear_fit(
                    [item[0] for item in cache_prefill_pairs],
                    [item[1] for item in cache_prefill_pairs],
                )
                if len(cache_prefill_pairs) >= 2
                else None
            ),
            "prefill_ms_by_computed_prompt_tokens": {
                key: summarize(values)
                for key, values in sorted(computed_prefill_groups.items())
            },
            "ttft_ms_by_request_hit_ratio": {
                key: summarize(cache_hit_ttfts[key])
                for key in cache_hit_bin_order
                if cache_hit_ttfts[key]
            },
            "prefill_ms_by_request_hit_ratio": {
                key: summarize(cache_hit_prefills[key])
                for key in cache_hit_bin_order
                if cache_hit_prefills[key]
            },
        },
        "multi_turn_crosscheck": {
            "sessions_with_complete_vllm_timing": complete_timing_sessions,
            "interactions_per_session": summarize(interactions_per_session),
            "vllm_requests_per_session": summarize(vllm_requests_per_session),
            "prompt_tokens_per_vllm_request": summarize(prompt_tokens),
            "completion_tokens_per_vllm_request": summarize(completion_tokens),
            "ttft_ms_per_vllm_request": summarize(ttfts),
            "tpot_ms_per_output_interval": summarize(tpots),
            "sum_ttft_plus_decode_ms_per_session": summarize(predicted_model_ms),
            "sum_engine_total_ms_per_session": summarize(engine_total_ms),
            "sum_client_http_ms_per_session": summarize(client_http_ms),
            "startup_ms_per_session": summarize(startup_ms),
            "inter_turn_tool_sandbox_ms_per_session": summarize(inter_turn_ms),
            "final_tail_ms_per_session": summarize(final_tail_ms),
            "accounted_ms_per_session": summarize(accounted_ms),
            "observed_session_total_ms": summarize(observed_session_ms),
            "crosscheck_session_total_ms": summarize(crosscheck_observed_session_ms),
            "accounted_over_observed_mean_ratio": (
                statistics.fmean(accounted_ratios) if accounted_ratios else None
            ),
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory_dir", type=Path)
    parser.add_argument("--session-start-ns", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.trajectory_dir, args.session_start_ns), indent=2))


if __name__ == "__main__":
    main()
