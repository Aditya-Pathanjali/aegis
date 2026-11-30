# Reference documents

These Markdown files are loaded into document search when the app starts. The research agent cites them by chunk ID, and the verifier checks those citations against this text.

| File | Source | Reuse |
|---|---|---|
| `cmapss_dataset_readme.md` | readme.txt from NASA's CMAPSSData.zip (Prognostics Center of Excellence data repository) | NASA open data |
| `nasa_cmapss_users_guide.md` | NASA/TM-2007-215026, *User's Guide for the Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)*, Frederick, DeCastro and Litt, 2007 ([NTRS 20070034949](https://ntrs.nasa.gov/citations/20070034949)) | NTRS: public use permitted |
| `faa_ac_120_17b_reliability.md` | FAA Advisory Circular 120-17B, *Reliability Program Methods—Standards for Determining Time Limitations*, 12/19/18 ([PDF](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_120-17B.pdf)) | U.S. government work |
| `fleet_data_dictionary.md` | Written for this project. Column symbols follow Table 2 of Saxena et al. (2008), the paper distributed with the dataset; descriptions and units follow Tables 1.2 and 1.3 of the NASA user's guide | Project file |

The NASA and FAA files are excerpts: the sections relevant to engine sensors, deterioration and reliability monitoring. Wording is kept, and tables are reformatted as lists so each fact stays in one searchable chunk.

To add a document, put a Markdown file here with front matter:

```markdown
---
title: "Document title"
publisher: "Who published it"
source_url: "https://..."
---
```
