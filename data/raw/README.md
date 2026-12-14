# Raw dataset files

These files are preserved copies of the official UCI Machine Learning Repository
download. They are not modified by the project. `.gitattributes` disables line
ending conversion for this directory's CSV and ZIP files.

- **Dataset:** Electrical Grid Stability Simulated Data (UCI ID 471)
- **Author:** Vadim Arzamasov (2018)
- **Source:** https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data
- **DOI:** https://doi.org/10.24432/C5PG66
- **License:** CC BY 4.0, https://creativecommons.org/licenses/by/4.0/

Files:

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `electrical_grid_stability_simulated_data.zip` | 2,418,013 | `32eeb20cf1877127aade7c9a76a6ab6f2ff1fdd05270bc591d549f26c7402cad` |
| `Data_for_UCI_named.csv` | 2,417,871 | `7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83` |

The checksums and complete feature dictionary are recorded in
`reports/dataset_metadata.json`. `scripts/acquire_dataset.py` verifies both files
and refuses unverified data.
