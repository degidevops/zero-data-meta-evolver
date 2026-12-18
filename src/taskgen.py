"""Generator kolam tugas parametrik (Fase 0).

Setiap keluarga tugas = deskripsi + signature fungsi + implementasi referensi
+ generator input acak untuk test TERSEMBUNYI. Model tidak pernah melihat test
hidden — hanya contoh kecil di prompt. Verifikasi lewat eksekusi (verifier.py).

Zero human-labeled training data: kolam tugas adalah infrastruktur (template).
Model hanya belajar dari solusinya sendiri yang terverifikasi benar.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Implementasi referensi. Nama fungsi SAMA PERSIS dengan nama target, supaya
# inspect.getsource() bisa dipakai untuk self-test pipeline.
# TANPA anotasi tipe — kode sumbernya harus aman dieksekusi di modul apa pun.
# ---------------------------------------------------------------------------

def digit_sum(n):
    return sum(int(c) for c in str(n))


def reverse_string(s):
    return s[::-1]


def is_palindrome(s):
    return s == s[::-1]


def gcd_pair(a, b):
    while b:
        a, b = b, a % b
    return a


def count_vowels(s):
    return sum(1 for c in s.lower() if c in "aeiou")


def second_largest(lst):
    distinct = sorted(set(lst), reverse=True)
    return distinct[1] if len(distinct) >= 2 else None


def factorial(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def binary_to_decimal(s):
    return int(s, 2)


def sum_of_multiples(n, x):
    return sum(i for i in range(x, n, x))


def reverse_words(s):
    return " ".join(s.split(" ")[::-1])


def flatten_list(lst):
    return [x for sub in lst for x in sub]


def rotate_list(lst, k):
    if not lst:
        return []
    k %= len(lst)
    if k == 0:
        return list(lst)
    return lst[-k:] + lst[:-k]


def leap_year(y):
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


# ---------------------------------------------------------------------------
# Generator input acak per keluarga (rentang dipilih agar butuh logika nyata,
# bukan hafalan contoh di prompt).
# ---------------------------------------------------------------------------

def _gen_digit_sum(rng):
    return (rng.randint(0, 10 ** 9),)


def _gen_reverse_string(rng):
    return ("".join(rng.choice("abcdefghij") for _ in range(rng.randint(3, 10))),)


def _gen_is_palindrome(rng):
    if rng.random() < 0.4:
        half = "".join(rng.choice("abc") for _ in range(rng.randint(1, 3)))
        mid = rng.choice("abc") if rng.random() < 0.3 else ""
        return (half + mid + half[::-1],)  # palindrom konstruks
    return ("".join(rng.choice("abc") for _ in range(rng.randint(3, 7))),)


def _gen_gcd_pair(rng):
    return (rng.randint(1, 10 ** 6), rng.randint(1, 10 ** 6))


def _gen_count_vowels(rng):
    return ("".join(rng.choice("aeioubcdfg") for _ in range(rng.randint(3, 15))),)


def _gen_second_largest(rng):
    k = rng.randint(3, 8)
    if rng.random() < 0.25:
        lst = [rng.randint(0, 20)] * k  # degenerate: semua sama -> None
    else:
        lst = [rng.randint(0, 50) for _ in range(k)]
    return (lst,)


def _gen_factorial(rng):
    return (rng.randint(0, 25),)


def _gen_fibonacci(rng):
    return (rng.randint(0, 30),)


def _gen_is_prime(rng):
    if rng.random() < 0.5:
        return (rng.randint(2, 200),)
    return (rng.randint(1000, 10 ** 6),)


def _gen_binary_to_decimal(rng):
    length = rng.randint(4, 16)
    bits = ["1"] + [rng.choice("01") for _ in range(length - 1)]
    rng.shuffle(bits)
    return ("".join(bits),)


def _gen_sum_of_multiples(rng):
    return (rng.randint(10, 10 ** 4), rng.randint(2, 97))


def _gen_reverse_words(rng):
    vocab = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
             "python", "code"]
    words = [rng.choice(vocab) for _ in range(rng.randint(2, 6))]
    return (" ".join(words),)


def _gen_flatten_list(rng):
    n_inner = rng.randint(1, 4)
    lst = [[rng.randint(0, 99) for _ in range(rng.randint(0, 4))]
           for _ in range(n_inner)]
    return (lst,)


def _gen_rotate_list(rng):
    lst = [rng.randint(0, 99) for _ in range(rng.randint(3, 8))]
    return (lst, rng.randint(0, 25))


def _gen_leap_year(rng):
    if rng.random() < 0.4:
        return (rng.choice([1900, 2000, 2100, 2400, 2024, 2023, 1999, 1800]),)
    return (rng.randint(1900, 2100),)


# ---------------------------------------------------------------------------
# Registry keluarga tugas
# ---------------------------------------------------------------------------

FAMILIES = [
    {
        "name": "digit_sum", "func": "digit_sum", "ref": digit_sum,
        "description": "Return the sum of the digits of a non-negative integer n.",
        "signature": "def digit_sum(n):",
        "example_args": [(123,), (9,)],
        "gen_inputs": _gen_digit_sum,
    },
    {
        "name": "reverse_string", "func": "reverse_string", "ref": reverse_string,
        "description": "Return the string s reversed (e.g. 'abcd' -> 'dcba').",
        "signature": "def reverse_string(s):",
        "example_args": [("abcd",)],
        "gen_inputs": _gen_reverse_string,
    },
    {
        "name": "is_palindrome", "func": "is_palindrome", "ref": is_palindrome,
        "description": ("Return True if the string s reads the same forwards and "
                        "backwards (exact match, case-sensitive), else False."),
        "signature": "def is_palindrome(s):",
        "example_args": [("madam",), ("hello",)],
        "gen_inputs": _gen_is_palindrome,
    },
    {
        "name": "gcd_pair", "func": "gcd_pair", "ref": gcd_pair,
        "description": "Return the greatest common divisor (GCD) of two positive integers a and b.",
        "signature": "def gcd_pair(a, b):",
        "example_args": [(12, 18)],
        "gen_inputs": _gen_gcd_pair,
    },
    {
        "name": "count_vowels", "func": "count_vowels", "ref": count_vowels,
        "description": "Return the number of vowels (a, e, i, o, u) in s, counting uppercase and lowercase.",
        "signature": "def count_vowels(s):",
        "example_args": [("hello world",)],
        "gen_inputs": _gen_count_vowels,
    },
    {
        "name": "second_largest", "func": "second_largest", "ref": second_largest,
        "description": ("Return the second largest DISTINCT value in the list of integers lst. "
                        "If there is no second distinct value (all elements equal), return None."),
        "signature": "def second_largest(lst):",
        "example_args": [([1, 2, 3, 4],), ([5, 5, 5],)],
        "gen_inputs": _gen_second_largest,
    },
    {
        "name": "factorial", "func": "factorial", "ref": factorial,
        "description": "Return n factorial (n!). By definition 0! = 1.",
        "signature": "def factorial(n):",
        "example_args": [(5,), (0,)],
        "gen_inputs": _gen_factorial,
    },
    {
        "name": "fibonacci", "func": "fibonacci", "ref": fibonacci,
        "description": "Return the n-th Fibonacci number, with F(0) = 0 and F(1) = 1.",
        "signature": "def fibonacci(n):",
        "example_args": [(10,)],
        "gen_inputs": _gen_fibonacci,
    },
    {
        "name": "is_prime", "func": "is_prime", "ref": is_prime,
        "description": "Return True if n is a prime number, else False. (0 and 1 are not prime.)",
        "signature": "def is_prime(n):",
        "example_args": [(7,), (9,)],
        "gen_inputs": _gen_is_prime,
    },
    {
        "name": "binary_to_decimal", "func": "binary_to_decimal", "ref": binary_to_decimal,
        "description": "Convert a binary string s (characters '0' and '1') to its decimal integer value.",
        "signature": "def binary_to_decimal(s):",
        "example_args": [("1010",)],
        "gen_inputs": _gen_binary_to_decimal,
    },
    {
        "name": "sum_of_multiples", "func": "sum_of_multiples", "ref": sum_of_multiples,
        "description": ("Return the sum of all positive multiples of x that are strictly "
                        "less than n (x >= 2, n >= 10)."),
        "signature": "def sum_of_multiples(n, x):",
        "example_args": [(10, 3)],  # 3 + 6 + 9 = 18
        "gen_inputs": _gen_sum_of_multiples,
    },
    {
        "name": "reverse_words", "func": "reverse_words", "ref": reverse_words,
        "description": ("Given a sentence of words separated by single spaces, return the "
                        "words in reverse order, joined by single spaces."),
        "signature": "def reverse_words(s):",
        "example_args": [("the quick brown fox",)],
        "gen_inputs": _gen_reverse_words,
    },
    {
        "name": "flatten_list", "func": "flatten_list", "ref": flatten_list,
        "description": ("lst is a list of lists of integers (at most two levels deep). "
                        "Return a single flat list preserving the original order."),
        "signature": "def flatten_list(lst):",
        "example_args": [([[1, 2], [3, 4]],)],
        "gen_inputs": _gen_flatten_list,
    },
    {
        "name": "rotate_list", "func": "rotate_list", "ref": rotate_list,
        "description": ("Rotate the list lst to the right by k positions. k may be larger "
                        "than len(lst); rotating by len(lst) leaves the list unchanged."),
        "signature": "def rotate_list(lst, k):",
        "example_args": [([1, 2, 3, 4, 5], 2)],  # -> [4, 5, 1, 2, 3]
        "gen_inputs": _gen_rotate_list,
    },
    {
        "name": "leap_year", "func": "leap_year", "ref": leap_year,
        "description": ("Return True if the year y is a leap year in the Gregorian calendar "
                        "(divisible by 4, but not by 100 unless also divisible by 400), else False."),
        "signature": "def leap_year(y):",
        "example_args": [(2024,), (1900,)],
        "gen_inputs": _gen_leap_year,
    },
]

FAMILY_NAMES = [f["name"] for f in FAMILIES]

PROMPT_TEMPLATE = """Write a Python function that solves the following task.

Task: {description}

Your function must have exactly this name and signature (complete the body):
{signature}

Examples:
{examples}

Rules:
- Reply with ONLY the function code, no explanations.
- Standard library imports (math, etc.) are allowed; third-party libraries are NOT.
- The function will be tested on inputs different from the examples above."""


@dataclass
class Task:
    family: str
    instance_id: str
    prompt: str
    func_name: str
    test_cases: list  # [{"args": [...], "expected": ...}, ...]


def _make_case(fam, rng):
    args = fam["gen_inputs"](rng)
    expected = fam["ref"](*args)
    json.dumps({"args": args, "expected": expected})  # pastikan JSON-safe
    return {"args": args, "expected": expected}


def make_task(fam, rng, instance_id, n_tests=8):
    cases, seen = [], set()
    attempts = 0
    while len(cases) < n_tests and attempts < n_tests * 20:
        attempts += 1
        c = _make_case(fam, rng)
        key = json.dumps(c["args"], sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        cases.append(c)

    ex_lines = []
    for ea in fam["example_args"]:
        out = fam["ref"](*ea)
        args_repr = ", ".join(repr(a) for a in ea)
        ex_lines.append(f"{fam['func']}({args_repr}) -> {repr(out)}")

    prompt = PROMPT_TEMPLATE.format(
        description=fam["description"],
        signature=fam["signature"],
        examples="\n".join(ex_lines),
    )
    return Task(family=fam["name"], instance_id=instance_id, prompt=prompt,
                func_name=fam["func"], test_cases=cases)


def make_pool(per_family, seed, name, n_tests=8):
    """Buat kolam tugas: per_family instance untuk tiap keluarga, seed tertentu.

    Seed yang sama + name yang sama = kolam identik (dipakai untuk eval beku).
    """
    rng = random.Random(seed)
    tasks = []
    for fam in FAMILIES:
        for i in range(per_family):
            iid = f"{name}-{fam['name']}-{i}"
            tasks.append(make_task(fam, rng, iid, n_tests))
    rng.shuffle(tasks)
    return tasks
