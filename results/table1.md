**Table 1.** Verification: maximum relative error of each gradient.

| Check | Compared | Max relative error | Tolerance | Passed |
| --- | --- | ---: | ---: | --- |
| closed form | graph | 3.0e-16 | 1e-10 | yes |
| closed form | graph reused | 3.0e-16 | 1e-10 | yes |
| closed form | tape | 3.0e-16 | 1e-10 | yes |
| closed form | tape reused | 3.0e-16 | 1e-10 | yes |
| finite differences | closed form | 1.2e-08 | 1e-06 | yes |
| finite differences | graph | 1.2e-08 | 1e-06 | yes |
| finite differences | graph reused | 1.2e-08 | 1e-06 | yes |
| finite differences | tape | 1.2e-08 | 1e-06 | yes |
| finite differences | tape reused | 1.2e-08 | 1e-06 | yes |
| across conditions | graph vs graph reused | 0 | 1e-12 | yes |
| across conditions | graph vs tape | 0 | 1e-12 | yes |
| across conditions | graph vs tape reused | 0 | 1e-12 | yes |
| across conditions | graph reused vs tape | 0 | 1e-12 | yes |
| across conditions | graph reused vs tape reused | 0 | 1e-12 | yes |
| across conditions | tape vs tape reused | 0 | 1e-12 | yes |
| every timed batch | graph vs tape rebuilt at β₀ | 0 | 1e-12 | yes |
| every timed batch | graph reused vs tape rebuilt at β₀ | 0 | 1e-12 | yes |
| every timed batch | tape vs tape rebuilt at β₀ | 0 | 1e-12 | yes |
| every timed batch | tape reused vs tape rebuilt at β₀ | 0 | 1e-12 | yes |

Errors are relative to the largest component of the reference gradient, at β₀. The timed-batch rows give the largest error over all R batches of each condition. The benchmark refuses timings above 1e-12.
