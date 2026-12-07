# Data

| File | Source | Licence | In git |
|---|---|---|---|
| `moneydata.xlsx` | MoneyData: Firat, Vytia, Vasudeva, Jiang, Laramee, *MoneyVis: Open Bank Transaction Data for Visualization and Beyond*, EuroVis 2023 Short Papers, https://doi.org/10.2312/evs.20231052. Mendeley Data, doi [10.17632/dnxtg6n4rv.1](https://data.mendeley.com/datasets/dnxtg6n4rv/1) (file `laramee26openBankTransactionData.xlsx`, SHA-256 `716eaf9ad4a3cf60dc9c9c8a20ed9a917c545a1b5f139f40ed91d2104faa3ff7`) | CC BY 4.0 | yes |
| `surgeai_us.csv` | `surgeAI_bank_transactions_dataset.csv` from https://github.com/gangula-karthik/Bank-Transaction-Classification | none stated | no: download it |
| `ryanward_au.csv` | `data/transactions.csv` from https://github.com/ryanward-io/bank-transaction-categoriser | MIT | no: download it |
| `label_mappings.json` | Surge AI US and Ryan Ward AU labels -> the app's 8 categories, rebuilt by `scripts/rebuild_mappings.py` to reproduce the report's counts and the synthetic models' scores | | yes |

Get the two test sets (from the project root):

```sh
curl -L -o data/surgeai_us.csv https://raw.githubusercontent.com/gangula-karthik/Bank-Transaction-Classification/HEAD/surgeAI_bank_transactions_dataset.csv
curl -L -o data/ryanward_au.csv https://raw.githubusercontent.com/ryanward-io/bank-transaction-categoriser/HEAD/data/transactions.csv
```

Mendeley blocks scripted downloads (Cloudflare check), so get `moneydata.xlsx` in a browser if it's missing.
The MoneyData mapping onto the 8 categories is in `src/moneydata.py`.
