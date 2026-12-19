"""Generator kolam tugas parametrik (Fase 0).

Setiap keluarga tugas = deskripsi + signature fungsi + implementasi referensi
+ generator input acak untuk test TERSEMBUNYI. Model tidak pernah melihat test
hidden — hanya contoh kecil di prompt. Verifikasi lewat eksekusi (verifier.py).

Zero human-labeled training data: kolam tugas adalah infrastruktur (template).
Model hanya belajar dari solusinya sendiri yang terverifikasi benar.
"""
from __future__ import annotations

import hashlib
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


def run_length_encode(s):
    if not s:
        return ""
    out = []
    cur = s[0]
    count = 1
    for ch in s[1:]:
        if ch == cur:
            count += 1
        else:
            out.append(f"{cur}{count}")
            cur = ch
            count = 1
    out.append(f"{cur}{count}")
    return "".join(out)


def binary_search(lst, x):
    lo, hi = 0, len(lst) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if lst[mid] == x:
            return mid
        if lst[mid] < x:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def merge_sorted(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def caesar_cipher(s, k):
    out = []
    for ch in s:
        if "a" <= ch <= "z":
            out.append(chr((ord(ch) - ord("a") + k) % 26 + ord("a")))
        elif "A" <= ch <= "Z":
            out.append(chr((ord(ch) - ord("A") + k) % 26 + ord("A")))
        else:
            out.append(ch)
    return "".join(out)


def pascal_row(n):
    row = [1]
    for _ in range(n):
        row = [1] + [row[i] + row[i + 1] for i in range(len(row) - 1)] + [1]
    return row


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


def _gen_run_length_encode(rng):
    parts = []
    for _ in range(rng.randint(1, 6)):
        ch = rng.choice("abc")
        parts.append(ch * rng.randint(1, 5))
    return ("".join(parts),)


def _gen_binary_search(rng):
    n = rng.randint(1, 12)
    lst = sorted(rng.sample(range(-50, 50), n))
    if rng.random() < 0.5:
        x = rng.choice(lst)  # pasti ada
    else:
        x = rng.randint(-60, 60)  # bisa ada / tidak ada
    return (lst, x)


def _gen_merge_sorted(rng):
    a = sorted(rng.randint(-50, 50) for _ in range(rng.randint(0, 6)))
    b = sorted(rng.randint(-50, 50) for _ in range(rng.randint(0, 6)))
    return (a, b)


def _gen_caesar_cipher(rng):
    if rng.random() < 0.5:
        s = rng.choice(["hello", "World", "Python 3.11", "abcXYZ", "a", "",
                        "Zig Zag!"])
    else:
        s = "".join(rng.choice("abcdefghijklmnopqrstuvwxyzABCXYZ 012!")
                    for _ in range(rng.randint(1, 12)))
    return (s, rng.randint(0, 30))  # k > 26 menguji wrap-around


def _gen_pascal_row(rng):
    return (rng.randint(0, 10),)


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
    # --- Keluarga tambahan (level lebih sulit; ditambahkan agar kolam eval
    #     tidak jenuh — pass@1 sempat 1.000 pada 15 keluarga pertama) --------
    {
        "name": "run_length_encode", "func": "run_length_encode",
        "ref": run_length_encode,
        "description": ("Compress the string s with run-length encoding: each run of "
                        "consecutive identical characters becomes the character "
                        "followed by its count (e.g. 'aaabb' -> 'a3b2'). "
                        "An empty string returns an empty string."),
        "signature": "def run_length_encode(s):",
        "example_args": [("aaabb",)],  # -> 'a3b2'
        "gen_inputs": _gen_run_length_encode,
    },
    {
        "name": "binary_search", "func": "binary_search", "ref": binary_search,
        "description": ("Given a sorted (ascending) list lst and a value x, return "
                        "the index of x in lst, or -1 if x is not present."),
        "signature": "def binary_search(lst, x):",
        "example_args": [([1, 3, 5, 7], 3)],  # -> 1
        "gen_inputs": _gen_binary_search,
    },
    {
        "name": "merge_sorted", "func": "merge_sorted", "ref": merge_sorted,
        "description": ("Given two sorted (ascending) lists of integers a and b, "
                        "return one sorted list containing all elements of both "
                        "(duplicates kept)."),
        "signature": "def merge_sorted(a, b):",
        "example_args": [([1, 3, 5], [2, 4])],  # -> [1, 2, 3, 4, 5]
        "gen_inputs": _gen_merge_sorted,
    },
    {
        "name": "caesar_cipher", "func": "caesar_cipher", "ref": caesar_cipher,
        "description": ("Shift every letter of s by k positions forward in the "
                        "alphabet, wrapping around (z -> a), preserving case. "
                        "Non-letter characters stay unchanged. k may exceed 26."),
        "signature": "def caesar_cipher(s, k):",
        "example_args": [
            ("abc", 1),      # -> 'bcd'      (shift sederhana)
            ("Zig Zag!", 3), # -> 'Clj Cdj!' (huruf besar/kecil + non-huruf)
            ("abcXYZ", 30),  # -> 'efgBCD'   (wrap-around, k > 26)
        ],
        "gen_inputs": _gen_caesar_cipher,
    },
    {
        "name": "pascal_row", "func": "pascal_row", "ref": pascal_row,
        "description": ("Return row n (0-indexed) of Pascal's triangle as a list "
                        "of n+1 integers (row 0 is [1])."),
        "signature": "def pascal_row(n):",
        "example_args": [(3,)],  # -> [1, 3, 3, 1]
        "gen_inputs": _gen_pascal_row,
    },
]

FAMILY_NAMES = [f["name"] for f in FAMILIES]


def families_signature():
    """Hash singkat definisi keluarga (deskripsi + contoh yang tampil di prompt).

    Dipakai gerbang keluarga mati di run_round.py untuk mengabaikan riwayat
    ronde yang dibuat dengan prompt lama: kalau deskripsi/contoh berubah,
    riwayat tidak berlaku lagi dan gerbang mulai dari nol.
    """
    payload = json.dumps([[f["name"], f["description"], f.get("example_args")]
                          for f in FAMILIES], sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]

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
