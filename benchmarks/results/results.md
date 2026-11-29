500,000 keys, 100-byte values, Python 3.13.7, SQLite 3.50.4, Windows-11-10.0.22631-SP0

| Workload | PyLSM | PyLSM (no bloom) | SQLite |
|---|---|---|---|
| Sequential writes (ops/s) | 28,600 | 37,066 | 21,340 |
| Random writes (ops/s) | 21,915 | 41,653 | 11,784 |
| Random reads (key exists) (ops/s) | 39,441 | 23,026 | 93,937 |
| Random reads (key missing) (ops/s) | 71,348 | 21,423 | 102,463 |
| Range scans (100 keys) (scans/s) | 3,929 | 6,415 | 18,427 |
| Random-write p99 latency (us) | 53 | 27 | 225 |
| Random-write worst case (ms) | 3,644.9 | 1,344.7 | 37.1 |
