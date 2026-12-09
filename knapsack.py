import argparse
import csv
import multiprocessing as mp
import os
import random
import statistics
import struct
import sys
import time
from bisect import bisect_right

if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    resource = None
else:
    try:
        import resource
    except ImportError:
        resource = None

MEMORY_LIMIT_MB = 2000

LEVELS = {
    "easy": [10, 15, 20, 25, 30],
    "medium": [35, 40, 50, 100, 200, 500],
    "hard": [100, 200, 500, 1000],
}

VALID_LEVEL_CHOICES = ["easy", "medium", "hard", "all"]
SEEDS = [1, 2, 3, 4, 5]


def generate(n, level, seed):
    if n > 1000:
        raise ValueError("n must be <= 1000")
    rng = random.Random(seed)

    match level:
        case "easy":
            weight = [rng.randint(1, 50) for _ in range(n)]
            value = [rng.randint(1, 100) for _ in range(n)]
            p = 0.5

        case "medium":
            weight = [rng.randint(1, 1000) for _ in range(n)]
            value = [w + rng.randint(0, 100) for w in weight]
            p = 0.3

        case "hard":
            weight = [rng.randint(10**4, 10**6) for _ in range(n)]
            value = [w + 1000 for w in weight]
            p = 0.5

        case _:
            raise ValueError("Invalid level")

    capacity = int(p * sum(weight))
    return weight, value, capacity


def brute(weight, value, capacity):
    n = len(weight)
    max_value = 0
    best_combination = []
    total_weight = 0
    total_value = 0
    selected = [False] * n
    previous_gray = 0

    for i in range(1 << n):
        gray = i ^ (i >> 1)

        if i > 0:
            changed_bit = gray ^ previous_gray
            j = changed_bit.bit_length() - 1

            if gray & changed_bit:
                selected[j] = True
                total_weight += weight[j]
                total_value += value[j]
            else:
                selected[j] = False
                total_weight -= weight[j]
                total_value -= value[j]

        previous_gray = gray

        if total_weight <= capacity and total_value > max_value:
            max_value = total_value
            best_combination = [j for j in range(n) if selected[j]]

    return max_value, best_combination


def backtracking(weight, value, capacity):
    n = len(weight)
    max_value = 0
    best_combination = []
    current_combination = []

    def backtrack(i, current_weight, current_value):
        nonlocal max_value, best_combination

        if current_weight > capacity:
            return

        if current_value > max_value:
            max_value = current_value
            best_combination = list(current_combination)

        if i == n:
            return

        current_combination.append(i)
        backtrack(i + 1, current_weight + weight[i], current_value + value[i])
        current_combination.pop()

        backtrack(i + 1, current_weight, current_value)

    backtrack(0, 0, 0)
    return max_value, best_combination


def dnc(weight, value, capacity):
    n = len(weight)
    middle = n // 2

    def generate_subsets(start, end):
        subsets = [(0, 0, [])]

        for i in range(start, end):
            new_subsets = []
            for w, v, combination in subsets:
                new_weight = w + weight[i]
                new_value = v + value[i]
                if new_weight <= capacity:
                    new_combination = combination + [i]
                    new_subsets.append((new_weight, new_value, new_combination))
            subsets += new_subsets

        return subsets

    left = generate_subsets(0, middle)
    right = generate_subsets(middle, n)

    right.sort(key=lambda x: x[0])

    best_subsets = []
    best_value = -1

    for w, v, combination in right:
        if v > best_value:
            best_value = v
            best_subsets.append((w, v, combination))

    weights = [w for w, v, c in best_subsets]

    max_value = 0
    best_combination = []

    for w, v, combination in left:
        remaining = capacity - w
        index = bisect_right(weights, remaining) - 1

        if index >= 0:
            right_weight, right_value, right_combination = best_subsets[index]
            total_value = v + right_value

            if total_value > max_value:
                max_value = total_value
                best_combination = combination + right_combination

    return max_value, best_combination


def greedy(weight, value, capacity):
    n = len(weight)
    indices = sorted(range(n), key=lambda i: value[i] / weight[i], reverse=True)

    total_weight = 0
    total_value = 0
    combination = []

    for i in indices:
        if total_weight + weight[i] <= capacity:
            total_weight += weight[i]
            total_value += value[i]
            combination.append(i)

    combination.sort()
    return total_value, combination


def greedy_best_single(weight, value, capacity):
    greedy_value, greedy_comb = greedy(weight, value, capacity)

    best_single_value = 0
    best_single_comb = []

    for i in range(len(weight)):
        if weight[i] <= capacity and value[i] > best_single_value:
            best_single_value = value[i]
            best_single_comb = [i]

    if best_single_value > greedy_value:
        return best_single_value, best_single_comb

    return greedy_value, greedy_comb


def dp_1d_memory_check(capacity):
    bytes_per_cell = sys.getsizeof(0) + struct.calcsize("P")
    estimated_bytes = (capacity + 1) * bytes_per_cell + sys.getsizeof([])
    limit_bytes = MEMORY_LIMIT_MB * 1024 * 1024
    return estimated_bytes <= limit_bytes


def dynamic_programming_1d(weight, value, capacity):
    if not dp_1d_memory_check(capacity):
        return "MEMOUT", None

    try:
        dp = [0] * (capacity + 1)
    except MemoryError:
        return "MEMOUT", None

    for i in range(len(weight)):
        wi = weight[i]
        vi = value[i]
        if wi > capacity:
            continue
        for w in range(capacity, wi - 1, -1):
            candidate = dp[w - wi] + vi
            if candidate > dp[w]:
                dp[w] = candidate
    return dp[capacity], []


def dp_memory_check(n, capacity):
    rows = n + 1
    columns = capacity + 1
    cells = rows * columns

    bytes_per_cell = sys.getsizeof(0) + struct.calcsize("P")

    estimated_bytes = (
        cells * bytes_per_cell
        + rows * sys.getsizeof([])
        + sys.getsizeof([])
    )

    limit_bytes = MEMORY_LIMIT_MB * 1024 * 1024

    return estimated_bytes <= limit_bytes


def dynamic_programming(weight, value, capacity):
    n = len(weight)

    if not dp_memory_check(n, capacity):
        return "MEMOUT", None

    try:
        dp = [
            [0 for _ in range(capacity + 1)]
            for _ in range(n + 1)
        ]
    except MemoryError:
        return "MEMOUT", None

    for i in range(1, n + 1):
        for w in range(capacity + 1):
            if weight[i - 1] <= w:
                dp[i][w] = max(
                    dp[i - 1][w],
                    value[i - 1] + dp[i - 1][w - weight[i - 1]]
                )
            else:
                dp[i][w] = dp[i - 1][w]

    max_value = dp[n][capacity]
    combination = []
    w = capacity

    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            combination.append(i - 1)
            w -= weight[i - 1]

    combination.reverse()

    return max_value, combination


if os.name == "nt":
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL


def peak_memory_mb():
    
    if os.name == "nt":
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if _psapi.GetProcessMemoryInfo(
            _kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return counters.PeakWorkingSetSize / (1024 * 1024)
        return 0.0

    if resource is None:
        return 0.0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return peak / (1024 * 1024)
    return peak / 1024


def worker(connection, function, args):
    try:
        result = function(*args)

        if isinstance(result, tuple) and result[0] == "MEMOUT":
            answer = "MEMOUT"
        else:
            answer = result

    except MemoryError:
        answer = "MEMOUT"

    except Exception:
        answer = "ERROR"

    connection.send((answer, peak_memory_mb()))
    connection.close()


def run_with_timeout(function, args, timeout_seconds=1800):
    parent, child = mp.Pipe(duplex=False)

    process = mp.Process(
        target=worker,
        args=(child, function, args)
    )

    process.start()
    child.close()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join()
        parent.close()
        return "TIMEOUT", 0

    if parent.poll():
        try:
            answer, peak = parent.recv()
        except EOFError:
            answer, peak = "ERROR", 0
    else:
        answer, peak = "ERROR", 0

    parent.close()
    return answer, peak


def measure_time(function, args, timeout=1800):
    times = []
    answer = None
    peak = 0

    for i in range(5):
        start = time.perf_counter()
        current_answer, current_peak = run_with_timeout(function, args, timeout)
        elapsed = time.perf_counter() - start

        if current_answer in ("TIMEOUT", "ERROR", "MEMOUT"):
            return current_answer, None, 0

        answer = current_answer
        peak = max(peak, current_peak)
        times.append(elapsed)

        if i == 0 and elapsed >= 1:
            break

    median_time = statistics.median(times)
    return answer, median_time, peak


ALGORITHMS = {
    "1": ("Brute force", brute),
    "brute": ("Brute force", brute),
    "2": ("Back tracking", backtracking),
    "backtracking": ("Back tracking", backtracking),
    "3": ("Divide and conquer", dnc),
    "dnc": ("Divide and conquer", dnc),
    "4": ("Greedy", greedy),
    "greedy": ("Greedy", greedy),
    "5": ("Greedy (best single)", greedy_best_single),
    "greedy_best_single": ("Greedy (best single)", greedy_best_single),
    "6": ("Dynamic programming (2D)", dynamic_programming),
    "dp": ("Dynamic programming (2D)", dynamic_programming),
    "dynamic_programming": ("Dynamic programming (2D)", dynamic_programming),
    "7": ("Dynamic programming (1D)", dynamic_programming_1d),
    "dp1d": ("Dynamic programming (1D)", dynamic_programming_1d),
    "dynamic_programming_1d": ("Dynamic programming (1D)", dynamic_programming_1d),
}

ALL_ALGORITHMS = [ALGORITHMS[str(k)] for k in range(1, 8)]


def parse_args():
    parser = argparse.ArgumentParser(description="0/1 Knapsack Benchmark Runner")
    parser.add_argument("--level", choices=VALID_LEVEL_CHOICES, default=None)
    parser.add_argument(
        "--per-algo-level",
        type=str,
        default=None,
        help="Comma-separated mapping like 'brute=easy,dp=medium,all=all' (or 'prompt' to choose per algorithm)",
    )
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--algorithm", type=str, default=None)
    parser.add_argument("--time-limit", type=int, default=1800)
    parser.add_argument("--csv", type=str, default="results.csv")
    parser.add_argument("--dp-vs-w", action="store_true")
    return parser.parse_args()


def resolve_levels(level_choice, n_filter):
    if level_choice and level_choice != "all":
        base = {level_choice: LEVELS[level_choice]}
    else:
        base = dict(LEVELS)

    if n_filter is not None:
        return {
            lvl: ([n_filter] if n_filter in sizes else [])
            for lvl, sizes in base.items()
        }
    return base


def prompt_level_for_algo(algo_name):
    while True:
        lvl = input(f"Select level for [{algo_name}] (easy / medium / hard / all): ").strip().lower()
        if lvl in VALID_LEVEL_CHOICES:
            return lvl
        print("Invalid level. Choose from: easy, medium, hard, all.")


def parse_per_algo_levels(spec, algos_to_run, default_level):
    mapping = {name: (default_level or "all") for name, _ in algos_to_run}
    if not spec:
        return mapping

    for item in spec.split(","):
        item = item.strip()
        if not item or "=" not in item:
            raise ValueError(f"Invalid --per-algo-level entry '{item}'. Expected 'algo=level'.")
        raw_algo, raw_lvl = [part.strip().lower() for part in item.split("=", 1)]
        if raw_lvl not in VALID_LEVEL_CHOICES:
            raise ValueError(f"Invalid level '{raw_lvl}' in --per-algo-level.")

        if raw_algo in ("all", "8"):
            for name, _ in algos_to_run:
                mapping[name] = raw_lvl
        elif raw_algo in ALGORITHMS:
            target_name, _ = ALGORITHMS[raw_algo]
            if target_name in mapping:
                mapping[target_name] = raw_lvl
        else:
            raise ValueError(f"Unknown algorithm '{raw_algo}' in --per-algo-level.")

    return mapping


def is_feasible(weight, value, capacity, best_value, chosen):
    if len(set(chosen)) != len(chosen):
        return False
    if any(i < 0 or i >= len(weight) for i in chosen):
        return False

    total_weight = sum(weight[i] for i in chosen)
    total_value = sum(value[i] for i in chosen)

    return total_weight <= capacity and total_value == best_value


def reference_value(weight, value, capacity, time_limit):
    answer, _ = run_with_timeout(dynamic_programming_1d, (weight, value, capacity), time_limit)
    if isinstance(answer, tuple):
        return answer[0]
    return None


def run_dp_vs_w(n, time_limit, csv_name="dp_vs_w.csv"):
    weight, value, _ = generate(n, "hard", 1)
    rows = []

    print("\nDP (1D) runtime vs W, n =", n)

    for rho in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]:
        capacity = int(rho * sum(weight))
        print("\nrho:", rho, "W:", capacity)

        answer, elapsed, peak = measure_time(
            dynamic_programming_1d,
            (weight, value, capacity),
            time_limit,
        )

        if answer in ("TIMEOUT", "MEMOUT", "ERROR"):
            print(answer)
            rows.append({
                "n": n, "rho": rho, "W": capacity, "best_value": "",
                "time_s": "", "peak_mem_mb": "", "status": answer
            })
        else:
            print("Value:", answer[0], "Time:", elapsed)
            rows.append({
                "n": n, "rho": rho, "W": capacity, "best_value": answer[0],
                "time_s": elapsed, "peak_mem_mb": peak, "status": "OK"
            })

    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["n", "rho", "W", "best_value", "time_s", "peak_mem_mb", "status"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved results to {csv_name}")


def main():
    total_start = time.perf_counter()
    args = parse_args()
    time_limit = args.time_limit

    if args.dp_vs_w:
        n = args.n if args.n is not None else 20
        run_dp_vs_w(n, time_limit)
        return

    interactive_mode = args.algorithm is None

    if args.algorithm:
        key = args.algorithm.strip().lower()
        if key in ("all", "8"):
            algos_to_run = ALL_ALGORITHMS
        elif key in ALGORITHMS:
            algos_to_run = [ALGORITHMS[key]]
        else:
            raise ValueError(f"Unknown algorithm: {args.algorithm}")
    else:
        print("\nAvailable algorithms:")
        print("  1 / brute               - Brute force")
        print("  2 / backtracking        - Back tracking")
        print("  3 / dnc                 - Divide and conquer")
        print("  4 / greedy              - Greedy")
        print("  5 / greedy_best_single  - Greedy (best single)")
        print("  6 / dp                  - Dynamic programming (2D with reconstruction)")
        print("  7 / dp1d                - Dynamic programming (1D O(W) space)")
        print("  8 / all                 - Run all algorithms")

        while True:
            choice = input("\nSelect algorithm to run: ").strip().lower()
            if choice in ("all", "8"):
                algos_to_run = ALL_ALGORITHMS
                break
            if choice in ALGORITHMS:
                algos_to_run = [ALGORITHMS[choice]]
                break
            print("Invalid choice.")

    if args.per_algo_level == "prompt":
        algo_level_map = {
            name: prompt_level_for_algo(name) for name, _ in algos_to_run
        }
    elif args.per_algo_level:
        algo_level_map = parse_per_algo_levels(args.per_algo_level, algos_to_run, args.level)
    elif interactive_mode and args.level is None:
        if len(algos_to_run) > 1:
            print("\nPick a level (easy / medium / hard / all) for each algorithm:")
        algo_level_map = {
            name: prompt_level_for_algo(name) for name, _ in algos_to_run
        }
    else:
        default_lvl = args.level if args.level else "all"
        algo_level_map = {name: default_lvl for name, _ in algos_to_run}

    seeds_to_run = [args.seed] if args.seed is not None else SEEDS
    rows = []

    total_generation = 0
    total_algorithm = 0
    total_verification = 0

    for algo_name, selected_algo in algos_to_run:
        chosen_level_opt = algo_level_map[algo_name]
        levels_to_run = resolve_levels(chosen_level_opt, args.n)

        print("\n==============================")
        print(f"ALGORITHM: {algo_name} | LEVEL OPTION: {chosen_level_opt}")

        for level, sizes in levels_to_run.items():
            if not sizes:
                continue
            print("\nLEVEL:", level.upper())
            algo_stopped = False

            for n in sizes:
                print("\nNumber of items:", n)

                for seed in seeds_to_run:
                    print("\nSeed:", seed)

                    gen_start = time.perf_counter()
                    weight, value, capacity = generate(n, level, seed)
                    generation_time = time.perf_counter() - gen_start
                    total_generation += generation_time

                    print("Capacity:", capacity)
                    print("Generation time:", generation_time)

                    if algo_stopped:
                        print(f"{algo_name}: skipped (previous timeout)")
                        rows.append({
                            "algorithm": algo_name,
                            "level": level,
                            "n": n,
                            "seed": seed,
                            "W": capacity,
                            "best_value": "",
                            "time_s": "",
                            "peak_mem_mb": "",
                            "gen_time_s": generation_time,
                            "verify_time_s": "",
                            "status": "TIMEOUT",
                            "gap_pct": "",
                        })
                        continue

                    print(f"\nRunning {algo_name.lower()}...")
                    algo_start = time.perf_counter()
                    algo_answer, elapsed, peak_memory = measure_time(
                        selected_algo,
                        (weight, value, capacity),
                        time_limit,
                    )
                    total_algorithm += time.perf_counter() - algo_start

                    if algo_answer in ("TIMEOUT", "MEMOUT", "ERROR"):
                        print(f"{algo_name}: {algo_answer}")
                        if algo_answer == "TIMEOUT":
                            algo_stopped = True
                        rows.append({
                            "algorithm": algo_name,
                            "level": level,
                            "n": n,
                            "seed": seed,
                            "W": capacity,
                            "best_value": "",
                            "time_s": "",
                            "peak_mem_mb": "",
                            "gen_time_s": generation_time,
                            "verify_time_s": "",
                            "status": algo_answer,
                            "gap_pct": "",
                        })
                    else:
                        verify_start = time.perf_counter()

                        best_val, chosen_items = algo_answer
                        if selected_algo is dynamic_programming_1d:
                            status = "OK"
                        elif is_feasible(weight, value, capacity, best_val, chosen_items):
                            status = "OK"
                        else:
                            status = "ERROR"
                            print("Feasibility check FAILED")

                        gap_pct = ""
                        if algo_name.startswith("Greedy"):
                            ref_val = reference_value(weight, value, capacity, time_limit)
                            if ref_val is not None and ref_val > 0:
                                gap_pct = round(((ref_val - best_val) / ref_val) * 100, 4)

                        print(f"{algo_name} value:", best_val)
                        print("Solution size:", len(chosen_items))
                        print("Time:", elapsed)
                        print("Peak memory (MB):", peak_memory)

                        verification_time = time.perf_counter() - verify_start
                        total_verification += verification_time

                        rows.append({
                            "algorithm": algo_name,
                            "level": level,
                            "n": n,
                            "seed": seed,
                            "W": capacity,
                            "best_value": best_val,
                            "time_s": elapsed,
                            "peak_mem_mb": peak_memory,
                            "gen_time_s": generation_time,
                            "verify_time_s": verification_time,
                            "status": status,
                            "gap_pct": gap_pct,
                        })

    if args.csv:
        write_start = time.perf_counter()
        fieldnames = [
            "algorithm", "level", "n", "seed", "W",
            "best_value", "time_s", "peak_mem_mb", "gen_time_s",
            "verify_time_s", "status", "gap_pct"
        ]
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved results to {args.csv}")
        total_verification += time.perf_counter() - write_start

    total_time = time.perf_counter() - total_start
    parts = {
        "(a) instance generation": total_generation,
        "(b) algorithm execution": total_algorithm,
        "(c) verification and output": total_verification,
    }

    print("\nEnd-to-end runtime of main():", total_time)
    for name, seconds in parts.items():
        print(f"  {name}: {seconds}")
    print("Dominant part:", max(parts, key=parts.get))


if __name__ == "__main__":
    main()