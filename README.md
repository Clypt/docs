# Clypt docs

The user guide for [Clypt](https://clypt.ai): the trading terminal, Island (the built-in secretary), every widget, trading, copy trading and funds. Published with Mintlify from the `main` branch.

## Structure

| Folder | What it covers |
|---|---|
| `index.mdx`, `get-started.mdx` | Home and a first session |
| `island/` | Island: asking, answers, alerts, briefings, orders, plans and credits, safety |
| `workspace/` | Workspaces, the Add Widget drawer, arranging, linking, the chart |
| `widgets/` | The widget catalogue, one page per drawer section |
| `trading/`, `copy/`, `funds/`, `account/` | Orders, positions, spot, fees, copy trading, deposits, withdrawals, the account page |
| `mobile/`, `help/` | The phone layout and the FAQ |
| `images/` | Screenshots (`.webp`) and drawer thumbnails (`widgets/thumbs`, light and `dark/`) |
| `style.css` | The design layer: tokens, typography and the `cl-*` components |
| `fonts/` | Geist and Newsreader (SIL Open Font License 1.1, see `fonts/OFL-*.txt`) |

Navigation, colours, logos and redirects live in `docs.json`. Old `/terminal/*` and `/ko/*` links redirect to the current pages.

## Preview locally

```bash
npm i -g mint
mint dev          # http://localhost:3000
mint broken-links
```

## Writing rules

- Every fact comes from the shipped product. Labels in **bold**, spelled as the UI shows them.
- Second person, short paragraphs, sentence-case headings.
- No internal names, vendor names the product doesn't show, or real account data. Screenshots use public screens or example accounts.
- Raw HTML in MDX uses `className`. `<figure>` is stripped by Mintlify: use the `cl-shot` blocks instead.
