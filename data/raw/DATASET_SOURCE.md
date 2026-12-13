# Adult Census Income Dataset - Source Documentation

## Dataset Name
Adult Census Income Dataset (also known as **Census Income Dataset** / **Adult**).

## Official Source
- **Repository:** UCI Machine Learning Repository
- **URL:** https://archive.ics.uci.edu/dataset/2/adult
- **Download Base:** `https://archive.ics.uci.edu/ml/machine-learning-databases/adult/`

## Dataset Authors / Donors
- **Ronny Kohavi** and **Barry Becker**
- Data Mining and Visualization, Silicon Graphics
- Extracted by Barry Becker from the 1994 US Census Bureau database.

## Dataset Description
The Adult Census Income dataset contains demographic and employment attributes extracted from the 1994 US Census database using the conditions `((AAGE>16) && (AGI>100) && (AFNLWGT>1) && (HRSWK>0))`. The prediction task is to determine whether a person makes over \$50,000 a year (`>50K` vs `<=50K`). Unknown values in the raw files are represented by `?`.

## Original File Names
- `adult.data` (training set)
- `adult.test` (test set; contains a 1-line header `|1x3 Cross validator` on line 1)
- `adult.names` (attribute descriptions and metadata)

## Dataset Record Counts
- **Training set (`adult.data`):** 32,561 records
- **Test set (`adult.test`):** 16,281 records
- **Total:** 48,842 records

## Original 14 Feature Names and Target

| # | Attribute | Type |
|---|---|---|
| 1 | `age` | continuous |
| 2 | `workclass` | categorical |
| 3 | `fnlwgt` | continuous |
| 4 | `education` | categorical |
| 5 | `education-num` | continuous |
| 6 | `marital-status` | categorical |
| 7 | `occupation` | categorical |
| 8 | `relationship` | categorical |
| 9 | `race` | categorical |
| 10 | `sex` | categorical |
| 11 | `capital-gain` | continuous |
| 12 | `capital-loss` | continuous |
| 13 | `hours-per-week` | continuous |
| 14 | `native-country` | categorical |
| **Target** | `income` (`>50K`, `<=50K`) | binary categorical |

## License
Creative Commons Attribution 4.0 International (**CC BY 4.0**).

## Official Citation
```bibtex
@misc{misc_adult_2,
  author       = {Becker, Barry and Kohavi, Ronny},
  title        = {{Adult}},
  year         = {1996},
  howpublished = {UCI Machine Learning Repository},
  note         = {DOI: https://doi.org/10.24432/C5XW20}
}
```
