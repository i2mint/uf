# About this build

This documentation was built on **2026-12-23 17:39 UTC** from commit 96177b9 on branch master, for **uf 0.1.21** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 96177b9486f69757a9636a060abf26af09825a6d |
| Branch              | master                                   |
| Tags at this commit | 0.1.21                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/uf             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/uf                                                                     |
| Run          | 51396437800                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | c91dad89d8fc321a4d800d0daf246b65c0006eab (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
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

Latest release: 0.1.21, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/uf && cd uf
git checkout 96177b9486f69757a9636a060abf26af09825a6d
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
