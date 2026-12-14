# polyfactors

**What actually moves together on Polymarket.** Factors, clusters, real cross-market links and same-subject markets, estimated properly from price history and exported as correlation loadings for [polykelly](https://github.com/idk-life-man/polykelly).

![correlation map of 214 Polymarket markets](assets/map.jpg)

## What 90 days of Polymarket looks like

Scan run on 2026-12-14: 214 liquid markets (top 600 events by 24h volume, at most 3 markets per event), 12h log-odds moves, 90 days.

- **The biggest factor explains 3.2% of moves.** Polymarket is mostly a pile of independent bets. Only 4 factors clear the random-matrix noise edge.
- **79% of markets move with nothing else.** Only 45 of 214 sit in any correlated cluster, and there are 34 real cross-event links out of 22,791 pairs.
- **The one real macro factor is risk-off.** BTC, SOL, ETH, HYPE and ZEC dip markets move together with "AI bubble burst", "Gold dips to $3,500" and "Nvidia under $4T" (13 markets across 8 events, loadings 0.39 to 0.65).
- **The rest are small, sharp clusters:** Fed decision outcomes, Venezuela leadership, box-office rivals (Spider-Man vs Avengers, negatively correlated), FDV ladders, NFL win totals.
- **Same subject, different events:** "Lutnick out as Commerce Secretary" vs "Lutnick leaves the administration" (r = 0.52), and the same pattern for Hegseth. The scan lists both prices so you can check they're consistent.

## Why it matters: sizing

Say you think those four crypto-dip markets are each 5 points underpriced ($1,000 bankroll):

| | total staked | expected log growth | P(lose 25%+) |
|---|---:|---:|---:|
| Kelly assuming independence | $307 | +0.009 | 22% |
| polykelly with polyfactors loadings | $190 | +0.014 | 0% |

Same beliefs, smaller book, higher growth, no 25% drawdowns. And because 79% of markets are genuinely independent, you can stay big everywhere else.

## Install and use

```bash
pip install git+https://github.com/idk-life-man/polyfactors

polyfactors scan -o scan.json         # live data, public APIs, no keys (a few minutes the first time, cached after)
polyfactors report scan.json          # factors, clusters, links, same-subject markets
polyfactors map scan.json -o map.html # the interactive map above
polyfactors apply scan.json book.json # write factor + loading into a polykelly book
```

With [polykelly](https://github.com/idk-life-man/polykelly):

```bash
polykelly import 0xYOUR_WALLET --cash 500   # -> book.json
polyfactors apply scan.json book.json        # correlations from real data
polykelly rebalance book.json                # sizes that account for them
```

Options: `--days`, `--bucket {1h,6h,12h,1d}`, `--events`, `--per-event`, `--fdr`, `--min-r`.

## How it works

1. **Universe.** The top N events by 24h volume, at most 3 markets each, so one 100-candidate election can't swamp the sample. Near-certain prices (below 4% or above 96%) and markets expiring within 14 days are skipped.
2. **History.** Data API v2 `prices-history`, pulled in 15-day chunks (the API's cap) and cached in SQLite.
3. **Log-odds moves.** Changes in log(p / (1 - p)), not raw prices, so a 5c market and a 50c market are comparable.
4. **Robust scaling.** Prediction markets jump. One shared jump (a resolution scare, a liquidity event) makes two unrelated markets look correlated under plain Pearson. Moves are scaled by MAD (which the jump can't inflate) and clipped at 2.5. On the live scan this cut the links from 353 to 53, and the ones removed were mostly nonsense (Maduro x Arsenal).
5. **Factors.** Eigenvalues of the correlation matrix are compared with the Marchenko-Pastur edge (1 + sqrt(N/T))^2. Anything below it is what pure noise produces. The Ledoit-Wolf shrinkage intensity is reported as a noise diagnostic (0.87 on this run, so most of the raw matrix is noise).
6. **Links.** Every pair gets a Fisher-z test, with Benjamini-Hochberg false discovery rate control at 5% plus an effect-size floor of |r| ≥ 0.25. That's 22,791 tests, so a raw p < 0.05 cutoff would invent over a thousand links.
7. **Clusters and loadings.** Louvain communities on the link graph. Then a one-factor model per cluster via iterated principal-axis factoring; members loading under 0.3 are dropped as independent. The loadings drop straight into polykelly's Gaussian copula, and separate clusters are separate, independent factors.

## Validation

`pytest` checks:
- recovery of planted clusters and loadings from synthetic factor data
- no factors and heavy shrinkage on pure noise
- false-link control under FDR
- exact one-factor recovery
- that a single shared jump no longer creates a link
- the full pipeline (universe, chunked history, panel, scan, polykelly export) against a fake API that enforces the 15-day cap

## Limits

- 12h buckets understate correlation between markets that trade at different times (the Epps effect). `--bucket 1d --days 180` is the slower, less biased alternative.
- Loadings come from correlations of price moves. polykelly uses them as correlations of outcomes, which is a reasonable approximation, not an identity.
- Correlations drift. Re-scan before resizing a book.
- Clusters use only binary markets for polykelly export. Multi-outcome events stay independent.

MIT licensed. Built by [@ashtoashhh](https://x.com/ashtoashhh).
