# Experiment: `grep` coverage in coding agent traces

Can a two-option limit plus a few common combinations match nearly as many `grep` calls as [Caruca’s four-option limit](https://arxiv.org/pdf/2510.14279)?

Across [100 SWE-bench Verified tasks](https://github.com/Xiaoyue0808/deepseek-swebench-trajectories/tree/9c99bef17da2eb89912218fc384f744e2f1cd129), `-rn --include` and `-rnl` matched **52 of 61 calls with three or four options (85.25%)**. These two combinations ranked highest each time one of the 12 repositories was held out.

| Option limit | Calls matched | Tasks with every retained call matched |
| --- | ---: | ---: |
| Two | 94.98% | 64/96 |
| **Two + both combinations** | **99.12%** | **87/96** |
| Four | 99.84% | 94/96 |

Coverage measures option matches. Caruca’s runtime was not tested.
