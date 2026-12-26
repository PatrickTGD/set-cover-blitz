"""Exact minimum set cover, as fast as Python allows.

Each instance is a batch of subsets of a universe of at most 40
elements, held as bit masks in plain integers. The solver first drops
empty, duplicate and dominated subsets (a subset of another subset can
never be in a strictly better cover). A greedy cover gives an upper
bound -- in fact the best of the greedy covers that start from each
subset in turn. Then a depth-first branch and bound proves the
optimum: it branches on the uncovered element with the fewest covering
subsets, dropping options dominated on the uncovered elements, and
prunes with two lower bounds -- the largest gains the subsets left
could still make must add up to the uncovered count, and a packing
bound, a set of uncovered elements no two of which share a subset,
each of which needs its own subset. A memo of the best depth at which
each uncovered mask was reached prunes repeats.
"""

import os


def solve_one(universe_size, subsets):
    full = (1 << universe_size) - 1
    masks = []
    seen = set()
    union = 0
    for mask in subsets:
        union |= mask
        if mask and mask not in seen:
            seen.add(mask)
            masks.append(mask)
    if union != full:
        return -1
    # Drop dominated subsets: keep only maximal masks.
    masks.sort(key=lambda mask: -mask.bit_count())
    maximal = []
    for mask in masks:
        for kept in maximal:
            if mask | kept == kept:
                break
        else:
            maximal.append(mask)
    masks = maximal
    if full in seen:
        return 1

    covering = [[] for _ in range(universe_size)]
    conflict = [0] * universe_size
    for mask in masks:
        rest = mask
        while rest:
            low = rest & -rest
            element = low.bit_length() - 1
            covering[element].append(mask)
            conflict[element] |= mask
            rest ^= low

    # Greedy upper bound: the best cover that starts from each subset.
    def greedy_from(first):
        uncovered = full & ~first
        count = 1
        while uncovered:
            best_mask = max(
                masks, key=lambda mask: (mask & uncovered).bit_count()
            )
            uncovered &= ~best_mask
            count += 1
        return count

    best = [min(greedy_from(mask) for mask in masks)]
    # Lower bound: a packing, and the universe over the largest subset.
    packing = 0
    pool = full
    while pool:
        low = pool & -pool
        packing += 1
        pool &= ~conflict[low.bit_length() - 1]
    largest = max(mask.bit_count() for mask in masks)
    lower = max(packing, (universe_size + largest - 1) // largest)
    if best[0] <= lower:
        return best[0]
    memo = {}

    def search(uncovered, depth, remaining):
        if not uncovered:
            if depth < best[0]:
                best[0] = depth
            return
        if depth + 1 >= best[0]:
            return
        known = memo.get(uncovered)
        if known is not None and known <= depth:
            return
        memo[uncovered] = depth
        slots = best[0] - depth - 1
        gains = sorted(
            ((mask & uncovered).bit_count() for mask in masks), reverse=True
        )
        if sum(gains[:slots]) < remaining:
            return
        # Packing bound: greedily pick uncovered elements that pairwise
        # share no subset; each one forces a distinct subset.
        packing = 0
        pool = uncovered
        while pool:
            low = pool & -pool
            element = low.bit_length() - 1
            packing += 1
            pool &= ~conflict[element]
        if depth + packing >= best[0]:
            return
        # Branch on the uncovered element with fewest covering subsets.
        chosen = None
        rest = uncovered
        while rest:
            low = rest & -rest
            element = low.bit_length() - 1
            options = covering[element]
            if chosen is None or len(options) < len(chosen):
                chosen = options
                if len(options) <= 2:
                    break
            rest ^= low
        # Options reduced to the uncovered elements, dominated ones out.
        options = []
        for mask in chosen:
            reduced = mask & uncovered
            if any(reduced | kept == kept for kept in options):
                continue
            options = [kept for kept in options if kept | reduced != reduced]
            options.append(reduced)
        options.sort(key=lambda mask: -mask.bit_count())
        for reduced in options:
            rest_uncovered = uncovered & ~reduced
            search(
                rest_uncovered, depth + 1, rest_uncovered.bit_count()
            )

    search(full, 0, universe_size)
    return best[0]


def main():
    input_directory = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_directory = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(input_directory)[0]
    with open(os.path.join(input_directory, name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    position = 0
    answers = []
    if numbers:
        total = numbers[0]
        position = 1
        for _ in range(total):
            universe_size, subset_count = numbers[position], numbers[position + 1]
            position += 2
            subsets = []
            for _ in range(subset_count):
                size = numbers[position]
                position += 1
                mask = 0
                for element in numbers[position : position + size]:
                    mask |= 1 << element
                position += size
                subsets.append(mask)
            answers.append(str(solve_one(universe_size, subsets)))
    os.makedirs(output_directory, exist_ok=True)
    output_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(output_directory, output_name), "w") as handle:
        handle.write("\n".join(answers) + ("\n" if answers else ""))


if __name__ == "__main__":
    main()
