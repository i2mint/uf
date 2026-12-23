# About this build

This documentation was built on **2026-12-23 16:58 UTC** from commit bd8e016 on branch master, for **uf 0.1.20** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | bd8e01625efdff016897ab4c174a757b2b39a7e2 |
| Branch              | master                                   |
| Tags at this commit | 0.1.20                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/uf             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/uf                                                                     |
| Run          | 51387683615                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 5cb6d1115e16d3569538781dda924a6ff31cd6ab (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.31  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                             |
|---------------|-----------------------------|
| theme         | auto (Sphinx theme shibuya) |
| accent        | #87346a                     |
| api_generator | autosummary                 |
| ignore        | tests/, scrap/, examples/   |
| agent_outputs | true                        |
| aggregates    | md                          |
| ai_artifacts  | true                        |

## Package on PyPI

Latest release: 0.1.20, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/uf && cd uf
git checkout bd8e01625efdff016897ab4c174a757b2b39a7e2
pip install "epythet==0.2.31"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
