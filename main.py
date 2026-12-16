#!/usr/bin/env python3
"""Factor up to 128 integers below 2^62, least CPU time.

Pipeline (stdlib only, deterministic, single process):
  * duplicate inputs factored once;
  * small prime factors stripped with one primorial gcd per number
    (the gcd runs in C, unlike a Python trial-division loop);
  * deterministic Miller-Rabin for < 2^64 via built-in pow (C);
  * perfect-square shortcut;
  * remaining hard composites are split by batch Pollard-Brent:
    rho runs modulo the product of a whole group of composites at
    once, so one Python loop advances every number in the group
    (CRT batching), with one gcd per 128-step segment.  The Brent
    phase state (x, r, k) is carried across splits by projecting
    x and y onto the remaining modulus -- never restarted.
"""
import os
import sys
from math import gcd, isqrt, prod

GROUP = 16
_SEGMENT = 64
_C0 = 1


def _small_primes(limit=5000):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i:limit + 1:i] = b"\x00" * ((limit - i * i) // i + 1)
    return [i for i, v in enumerate(sieve) if v]


_SMALL = _small_primes()
_PRIMORIAL = prod(_SMALL)
# Deterministic Miller-Rabin bases for n < 2^64.
_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    # Bases (2, 7, 61) decide every n < 2^32; the 7-base set < 2^64.
    for a in (2, 7, 61) if n < 4294967296 else _BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _strip_small(n, out):
    """Remove prime factors <= 5000 from n, appending them to out."""
    g = gcd(n, _PRIMORIAL)
    if g == 1:
        return n
    for p in _SMALL:
        if p * p > g:
            break
        if g % p == 0:
            while n % p == 0:
                out.append(p)
                n //= p
            while g % p == 0:
                g //= p
            if g == 1:
                break
    if g > 1:
        p = g
        while n % p == 0:
            out.append(p)
            n //= p
    return n


def _classify(idx, n, results, hard):
    if n == 1:
        return
    n = _strip_small(n, results[idx])
    if n == 1:
        return
    if is_prime(n):
        results[idx].append(n)
        return
    root = isqrt(n)
    if root * root == n:
        _classify(idx, root, results, hard)
        _classify(idx, root, results, hard)
        return
    hard.append((idx, n))


def _brent_single(n, c):
    """Classic Pollard-Brent for one composite; returns a factor."""
    y = 2
    r = 1
    q = 1
    g = 1
    x = ys = 0
    while g == 1:
        x = y
        for _ in range(r):
            y = (y * y + c) % n
        k = 0
        while k < r and g == 1:
            ys = y
            lim = _SEGMENT if _SEGMENT < r - k else r - k
            for _ in range(lim):
                y = (y * y + c) % n
                q = q * (x - y) % n
            g = gcd(q, n)
            k += _SEGMENT
        r <<= 1
    if g == n:
        g = 1
        while g == 1:
            ys = (ys * ys + c) % n
            g = gcd(x - ys, n)
    return g


def _split_batch(items, results, hard):
    """Batch Pollard-Brent over items=[(idx, n), ...] hard composites.

    Split pieces are classified into results/hard.  Returns a retry
    list of items this batch could not split (rare; caller retries
    them individually with a fresh polynomial).
    """
    retry = []
    pending = list(items)
    modulus = prod(n for _, n in pending)
    y = 2 % modulus
    c = _C0
    r = 1
    q = 1
    while pending:
        x = y
        for _ in range(r):
            y = (y * y + c) % modulus
        k = 0
        while k < r and pending:
            ys = y
            lim = _SEGMENT if _SEGMENT < r - k else r - k
            for _ in range(lim):
                y = (y * y + c) % modulus
                q = q * (x - y) % modulus
            k += lim
            if gcd(q, modulus) == 1:
                continue
            # Resolve each pending number against the segment product.
            remaining = []
            for idx, n in pending:
                g = gcd(q, n)
                if g == 1:
                    remaining.append((idx, n))
                    continue
                if g == n:
                    # Backtrack this segment step by step for n alone.
                    yy = ys % n
                    xx = x % n
                    g = 1
                    for _ in range(lim):
                        yy = (yy * yy + c) % n
                        g = gcd(xx - yy, n)
                        if g > 1:
                            break
                if 1 < g < n:
                    _classify(idx, g, results, hard)
                    _classify(idx, n // g, results, hard)
                else:
                    retry.append((idx, n))
            pending = remaining
            q = 1
            if pending:
                modulus = prod(n for _, n in pending)
                x %= modulus
                y %= modulus
        r <<= 1
        if r > (1 << 23):  # safety net; unreachable for n < 2^62
            retry.extend(pending)
            break
    return retry


def factor_all(numbers):
    # Factor each distinct value once.
    uniq = {}
    order = []
    for n in numbers:
        if n not in uniq:
            uniq[n] = len(order)
            order.append(n)
    results = [[] for _ in order]
    hard = []
    for idx, n in enumerate(order):
        if n >= 2:
            _classify(idx, n, results, hard)
    attempt = 0
    while hard:
        attempt += 1
        current, hard = hard, []
        retry = []
        for i in range(0, len(current), GROUP):
            retry.extend(_split_batch(current[i:i + GROUP], results, hard))
        for idx, n in retry:
            c = attempt + 1
            while True:
                g = _brent_single(n, c)
                if 1 < g < n:
                    break
                c += 1
            _classify(idx, g, results, hard)
            _classify(idx, n // g, results, hard)
    lines = []
    for factors in results:
        factors.sort()
        lines.append(" ".join(map(str, factors)))
    return [lines[uniq[n]] for n in numbers]


def solve_text(text):
    data = text.split()
    if not data:
        return ""
    n = int(data[0])
    numbers = [int(tok) for tok in data[1:1 + n]]
    return "\n".join(factor_all(numbers)) + "\n"


def main():
    # Grader form: the only file in /input is <id>.in -> /output/<id>.out
    try:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open(os.path.join("/input", name)) as fh:
                text = fh.read()
            with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
                fh.write(solve_text(text))
        return
    # Public-sample form: stdin -> stdout.
    sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
