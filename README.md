# polyfactors

**What actually moves together on Polymarket.** Factors, clusters, real cross-market links and duplicate markets, estimated properly from price history, and exported as loadings for [polykelly](https://github.com/idk-life-man/polykelly).

Work in progress: first results and the full write-up are coming shortly.

```bash
pip install git+https://github.com/idk-life-man/polyfactors
polyfactors scan -o scan.json      # pulls live data (public APIs, no keys)
polyfactors map scan.json          # interactive correlation map
```
