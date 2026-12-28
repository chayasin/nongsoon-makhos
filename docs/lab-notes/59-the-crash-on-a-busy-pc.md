# 59. The crash on a busy PC

- **Question:** Why does a start sometimes stop with `BrokenProcessPool` and no other message?
- **Answer:** A mistake in Python before 3.13.4. It asks Windows for the machine type in a side thread and waits one second. On a busy PC that thread comes too late and reads memory that is gone. We no longer let Python ask.
- **Status:** repaired: `makhos/__init__.py`
- **Topic:** Engine
- **Code:** `makhos/__init__.py`, `tests/test_machine_type.py`
- **Search:** BrokenProcessPool, access violation, 0xC0000005, 3221225477, WMI, platform.machine, crash, busy PC, ค้าง, เครื่องล่ม

28 December 2026

## What was seen

Programs with several processes sometimes stopped at the start. In a second try they ran. The exit code was always 3221225477 (reading memory that does not belong to the program).

## The first explanation was wrong

It looked like the cache of compiled code: several processes fill it at once at the first start, and numba writes it without a lock. That is a real weakness. In a made-up test with 4 processes, 122 of 160 stored functions were lost and one got the code of another.

So we put a lock around the cache. The crash stayed: **9 of 33 cold starts failed with the lock, 3 of 12 without.** The lock is not in the code. We never saw the weak cache cause a crash.

**Lesson:** showing that a mistake exists does not show that it is the mistake you are looking for.

## The real cause

A small helper wrote down the address of each crash. It was not in numba, but in `_wmi`, a part of Python:

1. numba and torch ask Python: what kind of machine is this?
2. Python asks Windows, in a side thread, and waits one second for it to get going.
3. On a busy PC the side thread has not begun by then. Python gives up and goes on. That is meant to be harmless.
4. The side thread begins, and reads its question from memory that Python has used for something else since then.

This is why the crash seemed to be in a different place each time: the main thread was already busy with something else. A cold start is only the most likely moment, because then every process compiles.

Python copies the question first since 3.13.4 ([python/cpython#134313](https://github.com/python/cpython/pull/134313)). No Python 3.12 has the repair.

## Proof

"As on a busy PC" is made here without load: each new thread begins 1.3 seconds late.

| Test | Without the repair | With it |
|---|---|---|
| Import the engine check, compile one function | 16 of 60 crash | 0 of 60 |
| The same with the teacher (torch) | 0 of 24 | 0 of 24 |
| Real first starts, cache empty, 4 processes | **24 of 24** | **0 of 24** |

In the first starts 28 crashes were written down, all at the same address: the first line of the side thread. The 2 crashes written down without the delay were there too. The delay makes the crash far more frequent than it is in real use.

Once a test with torch died with the same exit code while it loaded torch. Torch asks the same question, so it is probably the same mistake. It did not happen again, so this is not proven.

Without the delay, on a PC evenly busy, neither side crashed (0 of 10 and 0 of 11). That says nothing about the repair, and is why the delay was needed.

## The repair

`makhos/__init__.py` tells Python not to ask Windows. Python then reads the machine type from the environment (`AMD64`, the same answer). It costs no time: a first start took 59.3 s ± 5.4 before and 56.3 s ± 4.4 after, on a busy PC.

It works only if `makhos` is loaded before numba or torch. The programs in the package do that by themselves. **A script outside the package must import `makhos` first**, as the engine checks now do. `tests/test_machine_type.py` counts the questions to Windows: it must be 0.

With Python 3.13.4 or later the repair switches itself off and can be deleted.
