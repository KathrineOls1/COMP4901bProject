"""Standalone reference implementations for checking the selected fixtures."""

import inspect


def solution(task_id):
    function = globals()[task_id]
    source = inspect.getsource(function)
    return f"import sys\n\n{source}\nprint({task_id}(sys.stdin.buffer.read()))\n"


def abc387_a(data):
    a, b = map(int, data.split())
    return (a + b) ** 2


def abc388_c(data):
    from bisect import bisect_right

    _, *sizes = map(int, data.split())
    return sum(bisect_right(sizes, size // 2) for size in sizes)


def abc390_c(data):
    _, _, *grid = data.decode().split()
    black = [(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value == "#"]
    if not black:
        return "Yes" if any("?" in row for row in grid) else "No"
    rows, cols = zip(*black)
    for row in grid[min(rows):max(rows) + 1]:
        if "." in row[min(cols):max(cols) + 1]:
            return "No"
    return "Yes"


def abc391_d(data):
    values = iter(map(int, data.split()))
    n, width = next(values), next(values)
    columns = [[] for _ in range(width)]
    for block in range(n):
        x, y = next(values), next(values)
        columns[x - 1].append((y, block))
    for column in columns:
        column.sort()
    disappears = [float("inf")] * n
    for layer in zip(*columns):
        time = max(y for y, _ in layer)
        for _, block in layer:
            disappears[block] = time
    answers = []
    for _ in range(next(values)):
        time, block = next(values), next(values)
        answers.append("Yes" if time < disappears[block - 1] else "No")
    return "\n".join(answers)


def abc393_b(data):
    text = data.decode().strip()
    return sum(
        text[j] == "B" and text[2 * j - i] == "C"
        for i, letter in enumerate(text) if letter == "A"
        for j in range(i + 1, (len(text) + i + 1) // 2)
    )


def abc393_d(data):
    _, text = data.decode().split()
    positions = [i for i, character in enumerate(text) if character == "1"]
    adjusted = [position - i for i, position in enumerate(positions)]
    median = adjusted[len(adjusted) // 2]
    return sum(abs(position - median) for position in adjusted)


def abc394_c(data):
    text = list(data.decode().strip())
    for i in range(len(text) - 2, -1, -1):
        if text[i] == "W" and text[i + 1] == "A":
            text[i], text[i + 1] = "A", "C"
    return "".join(text)


def abc394_d(data):
    pairs = {")": "(", "]": "[", ">": "<"}
    stack = []
    for character in data.decode().strip():
        if character not in pairs:
            stack.append(character)
        elif not stack or stack.pop() != pairs[character]:
            return "No"
    return "Yes" if not stack else "No"


def abc395_a(data):
    _, *sequence = map(int, data.split())
    return "Yes" if all(a < b for a, b in zip(sequence, sequence[1:])) else "No"


def abc395_c(data):
    count, *sequence = map(int, data.split())
    last = {}
    best = count + 1
    for i, value in enumerate(sequence):
        if value in last:
            best = min(best, i - last[value] + 1)
        last[value] = i
    return best if best <= count else -1


def abc396_c(data):
    n, m, *balls = map(int, data.split())
    black = sorted(balls[:n], reverse=True)
    white = sorted(balls[n:n + m], reverse=True)
    positive = [value for value in black if value > 0]
    black_total = sum(positive)
    best = black_total
    total = black_total
    for count, white_value in enumerate(white[:n], start=1):
        total += white_value
        if count > len(positive):
            total += black[count - 1]
        best = max(best, total)
    return best


def abc397_c(data):
    from collections import Counter

    _, *sequence = map(int, data.split())
    left = set()
    right = Counter(sequence)
    best = 0
    for value in sequence[:-1]:
        left.add(value)
        right[value] -= 1
        if right[value] == 0:
            del right[value]
        best = max(best, len(left) + len(right))
    return best


def abc398_b(data):
    from collections import Counter

    counts = sorted(Counter(data.split()).values(), reverse=True)
    return "Yes" if len(counts) >= 2 and counts[0] >= 3 and counts[1] >= 2 else "No"


def abc398_c(data):
    from collections import Counter

    _, *values = map(int, data.split())
    counts = Counter(values)
    _, index = max(
        ((value, index) for index, value in enumerate(values, start=1) if counts[value] == 1),
        default=(0, -1),
    )
    return index


def abc399_b(data):
    _, *scores = map(int, data.split())
    ranks = {}
    for rank, score in enumerate(sorted(scores, reverse=True), start=1):
        ranks.setdefault(score, rank)
    return "\n".join(str(ranks[score]) for score in scores)


def abc399_c(data):
    values = iter(map(int, data.split()))
    n, m = next(values), next(values)
    parent = list(range(n + 1))
    size = [1] * (n + 1)

    def root(node):
        while node != parent[node]:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    redundant = 0
    for _ in range(m):
        a, b = root(next(values)), root(next(values))
        if a == b:
            redundant += 1
        else:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    return redundant


def abc400_b(data):
    base, exponent = map(int, data.split())
    total = 0
    term = 1
    for _ in range(exponent + 1):
        total += term
        if total > 10**9:
            return "inf"
        term *= base
    return total


def abc400_c(data):
    from math import isqrt

    n = int(data)
    return isqrt(n // 2) + isqrt(n // 4)
