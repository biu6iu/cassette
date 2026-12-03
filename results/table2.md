**Table 2.** Memory and recorded operations per gradient evaluation.

| Condition | Allocations | Peak bytes | Retained bytes | Recorded operations |
| --- | ---: | ---: | ---: | ---: |
| Graph | 68 | 51136 | 0 | 11 |
| Graph reused | 0 | 0 | 50720 | 11 |
| Tape | 0 | 0 | 66560 | 11 |
| Tape reused | 0 | 0 | 66560 | 11 |

Allocations and peak bytes are for one warm call. Peak bytes are the bytes requested above the level before the call, excluding allocator overhead. Retained bytes are held by the recording between calls. Recorded operations include the 3 inputs (β, y and the prior constant).
