# About this build

This documentation was built on **2026-12-23 18:31 UTC** from commit 6c27410 on branch master, for **uf 0.1.22** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 6c274101231e22cfdc525173311952df9467f42c |
| Branch              | master                                   |
| Tags at this commit | 0.1.22                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/uf             |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/uf                                                                     |
| Run          | 51407082696                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 33f38c6dfe1c86ae281d732e141070f2262f9046 (in the history of the built commit) |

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

Latest release: 0.1.22, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/uf && cd uf
git checkout 6c274101231e22cfdc525173311952df9467f42c
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
