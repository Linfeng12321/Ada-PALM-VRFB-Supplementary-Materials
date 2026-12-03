# Data sources and access

No raw dataset is redistributed in this software repository. Obtain the indicated version from its original source and review its terms before local use. The software license does not replace those terms.

| Data | Identified source | Local input |
|---|---|---|
| Glazkov stack | Glazkov et al., Data in Brief 31 (2020), 105840; https://doi.org/10.1016/j.dib.2020.105840 | Original supplementary `mmc2.txt`, preserving Cycle/Step headers |
| Montiel electrolyte experiments | Mendeley Data v2, https://doi.org/10.17632/fgz5md6dzs.2 | `Experiment 1.csv` through `Experiment 4.csv`; semicolon delimiter; original file hashes in configs/montiel_source_manifest.json |
| Sandia batch cell | Lee et al., Journal of Electrochemical Energy Conversion and Storage 17 (2020), 011008; https://doi.org/10.1115/1.4044156; source data https://www.sandia.gov/app/uploads/sites/163/2022/02/README_VRFB_Data.pdf | Original `Batch_Data 1.xlsx` |
| Steady hydraulic measurements | Gundlapalli and Jayanti, Mendeley Data v2, https://doi.org/10.17632/8ww2kxnbzv.2 | Original workbook pressure-drop sheet |
| Self-built platform | Author-controlled experimental export | Authorized original workbook only; no public data or weights supplied |

Montiel's retained v2 metadata identifies **CC BY-NC-ND 4.0**. Raw files, adapted trajectories and trained weights are not redistributed here. Its two electrolyte temperatures describe separate circuits, not inlet/outlet temperatures on one flow path. The pressure dataset's retained metadata identifies CC BY 4.0; its original source and authors must still be cited. No permission is inferred for Sandia or Glazkov redistribution merely from a paper citation.

Preparation is local and never modifies the original inputs. Check `python -m vrfb_release.cli prepare --help` for the workspace, source manifest and common-configuration arguments. No download code uses account cookies or private tokens.
