# Crack 128 Big Numbers: Fastest Python Factorer

[![make.fun bounty](https://make.fun/badge/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb.svg)](https://make.fun/bounty/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb)
[![entry rank](https://make.fun/badge/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb/Rapisterr/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb/rank.svg)](https://make.fun/bounty/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb)
[![entry reward](https://make.fun/badge/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb/Rapisterr/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb/reward.svg)](https://make.fun/bounty/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb)

An entry for the make.fun bounty
[Crack 128 Big Numbers: Fastest Python Factorer](https://make.fun/bounty/u-bryanphan-crack-128-big-numbers-fastest-python-7c7273eb):
factor up to 128 integers below 2^62, each test inside 0.75 seconds,
least CPU time wins.

## Approach

`main.py` is pure standard-library Python with no randomness, so two
runs produce identical bytes:

- every prime factor up to 30,000 is stripped for all inputs at once
  with a remainder tree over the primorial, so shared C-speed big-int
  reductions replace per-number trial division;
- primality is decided by deterministic Miller-Rabin — Sinclair's
  seven-base set proven for all n < 2^64, with smaller proven prime-base
  sets for smaller n, all through the built-in three-argument `pow`;
- remaining composites split with Pollard's rho in Brent's form,
  batching the gcd over blocks of steps and restarting with the next
  polynomial constant if a batch overshoots;
- perfect squares split via `math.isqrt` without invoking rho, repeated
  inputs are answered from a cache, and output is joined once.

## Running it

The grader runs `python3 -P -s main.py`; the program reads the single
`/input/<id>.in` file and writes `/output/<id>.out`, one line of
space-separated prime factors per input integer, in non-decreasing
order. For a quick local check, pipe the brief's sample on stdin:

```sh
printf '3\n360\n999999937\n1000000016000000063\n' | python3 main.py
# 2 2 2 3 3 5
# 999999937
# 1000000007 1000000009
```
