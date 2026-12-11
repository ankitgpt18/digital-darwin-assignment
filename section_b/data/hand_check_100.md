# Section B: 100-Row Hand-Check Audit Log

- **Dataset Totals:** Train = 1500, Val = 200, Test = 200
- **Word Count Range Verified (All 1,900 rows):** strictly 80-200 words
- **Disjoint Vendor Pools Verified:** Train (30), Val (8), Test (8)

| # | ID | Words | `doc_type` | `payment_mode` | `gstin` | `invoice_date` | `total_inr` | Check |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| 1 | TR-0299 | 139 | proforma_invoice | neft | 33WZUPP3391P8ZK | 2025-08-28 | 45119.75 | PASS |
| 2 | TR-0942 | 144 | delivery_challan | cheque | 36VSPPS7525R2ZX | 2026-08-07 | 536180.45 | PASS |
| 3 | TR-0932 | 149 | bill_of_supply | upi | 33WQVFV9128V7Z2 | 2025-05-01 | 321331.07 | PASS |
| 4 | TR-0358 | 131 | proforma_invoice | neft | 03GHAPR1251H5ZJ | 2026-10-03 | 301589.75 | PASS |
| 5 | TR-1445 | 146 | bill_of_supply | neft | 36JCYFH8209M4Z2 | 2026-06-20 | 49811.99 | PASS |
| 6 | TR-0805 | 144 | debit_note | None | 36NLBPY2923V1ZS | 2026-08-28 | 35874.96 | PASS |
| 7 | TR-1500 | 146 | debit_note | cheque | 06SLAPB8929H9ZH | 2025-06-26 | 196803.97 | PASS |
| 8 | TR-0717 | 150 | delivery_challan | cash | 33SWZFQ3448G9ZT | None | 20446.41 | PASS |
| 9 | TR-0888 | 146 | tax_invoice | rtgs | 03PSDCW5182Z9ZN | 2025-06-07 | 152637.44 | PASS |
| 10 | TR-1039 | 145 | proforma_invoice | cheque | 29XQDPU1530L4ZT | 2025-08-12 | 99149.74 | PASS |
| 11 | TR-0226 | 145 | proforma_invoice | rtgs | 23AERPZ1313E3ZH | 2026-09-10 | 937863.03 | PASS |
| 12 | TR-1092 | 146 | debit_note | rtgs | 24CPSPX7403V3ZH | 2025-07-09 | 800992.18 | PASS |
| 13 | TR-0249 | 148 | tax_invoice | neft | 07WEKHP1908M2ZY | 2026-01-17 | 96681.65 | PASS |
| 14 | TR-0165 | 147 | credit_note | cheque | 07UPPCQ5964S4ZN | 2026-01-19 | 178124.31 | PASS |
| 15 | TR-0934 | 127 | bill_of_supply | upi | 27URPPW3501X3ZY | 2026-04-07 | 135529.05 | PASS |
| 16 | TR-0540 | 131 | debit_note | cash | 06ZUCHU7227M2ZV | 2026-10-08 | 283035.92 | PASS |
| 17 | TR-0099 | 144 | delivery_challan | credit | 07ETZFL7393N9ZM | 2026-06-15 | 145124.28 | PASS |
| 18 | TR-1350 | 148 | tax_invoice | upi | 06GAHCZ3856M8ZA | 2026-05-26 | 109375.48 | PASS |
| 19 | TR-1327 | 146 | proforma_invoice | neft | 06VHWCY7921R1Z2 | 2025-06-05 | 830597.19 | PASS |
| 20 | TR-0419 | 132 | debit_note | rtgs | 23YDSFX1235A4ZJ | 2026-07-16 | 283172.8 | PASS |
| 21 | TR-0687 | 148 | bill_of_supply | cheque | 07LTBFH7578J1ZK | 2025-06-09 | 291653.91 | PASS |
| 22 | TR-0471 | 147 | delivery_challan | cash | 07MKQHL1403S8ZL | 2026-04-01 | 251530.26 | PASS |
| 23 | TR-0634 | 147 | tax_invoice | rtgs | 19VBTCY3681W5ZV | 2026-09-09 | 137798.32 | PASS |
| 24 | TR-0418 | 144 | delivery_challan | None | 19TTYCQ6717B2ZA | 2025-08-15 | 220860.6 | PASS |
| 25 | TR-0366 | 148 | bill_of_supply | cheque | 23HMCFN3117L9ZE | 2026-08-18 | 154880.38 | PASS |
| 26 | TR-0289 | 153 | proforma_invoice | upi | 06QTUCV5127S4ZO | 2026-07-28 | 298866.29 | PASS |
| 27 | TR-0387 | 133 | debit_note | cash | 23DBMCZ2356U8Z1 | 2025-05-08 | 194116.42 | PASS |
| 28 | TR-0711 | 137 | proforma_invoice | upi | 27FBVCG2313C5ZG | 2026-09-26 | 28819.98 | PASS |
| 29 | TR-0758 | 130 | debit_note | rtgs | 07JPQPZ1134L6ZV | 2025-09-04 | 808424.37 | PASS |
| 30 | TR-1283 | 145 | tax_invoice | neft | 29BZPHG2062W5ZO | 2025-10-25 | 12792.82 | PASS |
| 31 | TR-0840 | 133 | tax_invoice | None | 19WCJHE4488G9ZY | 2025-08-13 | 471171.86 | PASS |
| 32 | TR-0432 | 128 | bill_of_supply | cheque | 29VRNPW2282T8ZM | 2026-03-28 | 454398.56 | PASS |
| 33 | TR-0826 | 144 | credit_note | credit | 29NDBFA9398G2ZG | 2025-06-12 | 17864.73 | PASS |
| 34 | TR-0945 | 135 | bill_of_supply | rtgs | 27CGTPR2611X1Z5 | 2026-06-29 | 207555.51 | PASS |
| 35 | TR-1138 | 142 | proforma_invoice | neft | 06YDMPC5079J6ZI | 2026-08-29 | 255724.87 | PASS |
| 36 | TR-0565 | 140 | tax_invoice | neft | 36YUKFV2042Z9Z4 | 2026-02-12 | 245256.32 | PASS |
| 37 | TR-0769 | 132 | proforma_invoice | cheque | 29GFNHX5881P2Z9 | 2025-09-30 | 176602.91 | PASS |
| 38 | TR-0329 | 146 | credit_note | credit | 23XNGFA3555C1ZM | 2026-09-26 | 288295.9 | PASS |
| 39 | TR-1329 | 145 | delivery_challan | cash | None | 2025-12-25 | 245425.56 | PASS |
| 40 | TR-1308 | 148 | delivery_challan | rtgs | 19SRUHU3026N1ZT | None | 354420.56 | PASS |
| 41 | TR-0255 | 150 | credit_note | cash | 07UMGPY8803U8Z3 | 2025-06-09 | 529698.78 | PASS |
| 42 | TR-0370 | 150 | bill_of_supply | None | 07YFLPX8612Y7Z4 | None | 16880.36 | PASS |
| 43 | TR-0012 | 137 | tax_invoice | upi | 33NARHF7833Q8ZX | 2025-08-31 | 87007.54 | PASS |
| 44 | TR-1235 | 145 | bill_of_supply | None | 33ZJLFE1247T1ZQ | 2026-10-14 | 47878.88 | PASS |
| 45 | TR-0811 | 144 | tax_invoice | upi | 07UJGCM4117Y4ZH | 2025-11-24 | 505857.95 | PASS |
| 46 | TR-0303 | 132 | delivery_challan | cash | None | 2026-05-29 | 66833.51 | PASS |
| 47 | TR-1160 | 144 | tax_invoice | neft | None | 2026-06-27 | 71962.68 | PASS |
| 48 | TR-0333 | 129 | debit_note | credit | 24AFMCJ4831D1ZG | 2025-08-31 | 507219.62 | PASS |
| 49 | TR-0395 | 139 | tax_invoice | cash | 29MLCPY2118C6ZQ | 2025-10-24 | 66840.48 | PASS |
| 50 | TR-0343 | 153 | debit_note | neft | 24JNYPD8787Z9ZP | 2025-10-05 | 62498.74 | PASS |
| 51 | VL-0007 | 131 | debit_note | cheque | 29GWACV4132Y5ZW | 2025-04-13 | 632473.84 | PASS |
| 52 | VL-0171 | 134 | bill_of_supply | rtgs | 29TXPHF9771Q2Z4 | 2026-09-04 | 76686.49 | PASS |
| 53 | VL-0061 | 151 | credit_note | cheque | 23KHTPQ3721G4ZV | 2026-07-04 | 587203.46 | PASS |
| 54 | VL-0115 | 131 | bill_of_supply | neft | 36BTCCC8547W4ZF | 2026-08-03 | 266983.65 | PASS |
| 55 | VL-0164 | 130 | credit_note | cash | 07YCEPY8496S6ZB | 2025-10-11 | 229486.73 | PASS |
| 56 | VL-0100 | 141 | proforma_invoice | rtgs | None | 2025-08-26 | 42284.03 | PASS |
| 57 | VL-0033 | 146 | tax_invoice | cheque | 03NPDFM6085G3Z4 | 2025-05-24 | 576187.32 | PASS |
| 58 | VL-0160 | 151 | proforma_invoice | upi | 06LLSPQ1151M7Z6 | 2026-01-05 | 20079.96 | PASS |
| 59 | VL-0142 | 152 | debit_note | cheque | 29WZSPL3070B2ZM | 2026-10-28 | 125741.65 | PASS |
| 60 | VL-0014 | 134 | credit_note | neft | 03TTJHJ9753X5ZD | 2026-08-25 | 360757.2 | PASS |
| 61 | VL-0156 | 132 | tax_invoice | cheque | 24XFYFV1702J8ZR | 2026-08-24 | 352272.85 | PASS |
| 62 | VL-0064 | 128 | delivery_challan | cash | 24JKYCG8173M7ZN | 2025-10-06 | 585634.61 | PASS |
| 63 | VL-0184 | 149 | delivery_challan | cash | 36BXDPT9546P5ZA | 2025-11-12 | 175573.85 | PASS |
| 64 | VL-0159 | 143 | delivery_challan | rtgs | 23CQSHJ1043V7ZG | 2026-02-04 | 279684.63 | PASS |
| 65 | VL-0130 | 142 | tax_invoice | cash | 07MWLPE6474Z2ZV | 2026-08-11 | 58021.65 | PASS |
| 66 | VL-0183 | 126 | credit_note | upi | 27EJLFX4399B2Z2 | 2025-12-15 | 200228.26 | PASS |
| 67 | VL-0075 | 147 | tax_invoice | cheque | 23SSCHM4266X9ZO | 2025-09-25 | 479645.71 | PASS |
| 68 | VL-0177 | 135 | debit_note | cash | 03ENNCD7256A9ZT | 2025-08-02 | 13849.29 | PASS |
| 69 | VL-0152 | 154 | credit_note | credit | 23DBMPC5906P4Z9 | 2025-09-06 | 96348.99 | PASS |
| 70 | VL-0087 | 133 | tax_invoice | cheque | None | 2025-09-07 | None | PASS |
| 71 | VL-0136 | 147 | bill_of_supply | upi | 27DVCHX3840R4Z1 | 2025-05-19 | 261216.88 | PASS |
| 72 | VL-0175 | 142 | debit_note | rtgs | None | 2026-04-08 | 116423.05 | PASS |
| 73 | VL-0088 | 134 | tax_invoice | None | 03NSJHD7263R7Z8 | 2026-10-24 | 4769.88 | PASS |
| 74 | VL-0139 | 143 | proforma_invoice | cheque | 03KABCC1099H5ZK | 2025-11-05 | 139815.24 | PASS |
| 75 | VL-0093 | 132 | delivery_challan | upi | 29UQMPS8142K5ZC | 2025-12-12 | 403239.8 | PASS |
| 76 | TS-0124 | 151 | tax_invoice | rtgs | 07TUJFW2054Z8Z7 | 2026-07-26 | 528876.44 | PASS |
| 77 | TS-0103 | 154 | credit_note | credit | 23QDZCY2648K8ZP | 2026-01-31 | 36880.99 | PASS |
| 78 | TS-0195 | 145 | proforma_invoice | cheque | 29WVRPU3454L2ZX | 2025-06-04 | 18636.66 | PASS |
| 79 | TS-0016 | 147 | debit_note | cash | 36AAYHT1274D8ZJ | 2026-05-27 | 7895.56 | PASS |
| 80 | TS-0026 | 150 | bill_of_supply | upi | 24UNCPD9801W9ZP | 2026-04-29 | 80964.11 | PASS |
| 81 | TS-0077 | 147 | delivery_challan | credit | 07YGYCH1069P7ZH | None | 124770.04 | PASS |
| 82 | TS-0167 | 147 | credit_note | rtgs | 33FZAFB6794D3Z1 | 2026-03-06 | 430800.92 | PASS |
| 83 | TS-0112 | 149 | tax_invoice | cash | 33WHYHH3496C6ZT | 2025-08-07 | 211759.97 | PASS |
| 84 | TS-0065 | 144 | bill_of_supply | None | 23BPFCS4740D3ZS | None | 468290.15 | PASS |
| 85 | TS-0062 | 151 | bill_of_supply | rtgs | 36GYUCR9680Y6ZT | 2026-09-04 | 214656.31 | PASS |
| 86 | TS-0181 | 146 | tax_invoice | cheque | 19XDVHA7346T5Z5 | 2025-06-07 | 598004.23 | PASS |
| 87 | TS-0183 | 143 | bill_of_supply | neft | 27JVNHZ9209R4ZB | 2026-06-07 | 388963.18 | PASS |
| 88 | TS-0193 | 147 | debit_note | neft | 27NYCCR3296Q4ZT | 2026-08-31 | 603849.12 | PASS |
| 89 | TS-0132 | 150 | debit_note | credit | 27GXACJ9619J4ZN | 2026-10-12 | 30438.22 | PASS |
| 90 | TS-0127 | 150 | debit_note | credit | 06NLFPH2626X9ZW | 2025-07-28 | 204798.05 | PASS |
| 91 | TS-0150 | 149 | proforma_invoice | upi | 03FVBFA9403T3ZV | 2025-05-18 | 533860.99 | PASS |
| 92 | TS-0066 | 149 | debit_note | upi | 24XFMCL9893G1ZX | 2025-07-21 | 535288.16 | PASS |
| 93 | TS-0038 | 148 | debit_note | neft | 27UJCPT4274A6ZM | 2025-12-21 | 604681.53 | PASS |
| 94 | TS-0015 | 146 | credit_note | neft | 07DVBHJ7533Y6ZW | 2025-12-27 | 211387.28 | PASS |
| 95 | TS-0174 | 148 | bill_of_supply | rtgs | 23WNHPU6456Z9ZS | 2026-05-15 | 8649.87 | PASS |
| 96 | TS-0185 | 153 | delivery_challan | cheque | 29XXTFE8642R2Z7 | 2026-03-07 | 597961.93 | PASS |
| 97 | TS-0084 | 153 | credit_note | rtgs | 24JEFPY2919G2Z2 | 2025-06-23 | 304458.87 | PASS |
| 98 | TS-0043 | 149 | proforma_invoice | rtgs | 27NSBFF8016V8Z6 | 2026-10-27 | 328473.52 | PASS |
| 99 | TS-0014 | 147 | debit_note | neft | 19DFYFG7866D8Z1 | 2025-06-09 | 451374.84 | PASS |
| 100 | TS-0071 | 151 | delivery_challan | cash | 03JEGCT6825E4ZY | 2026-03-28 | 58491.99 | PASS |

## Audit Findings (100 Hand-Checked Rows)
- Null field distribution in audited sample: `{"invoice_date": 5, "vendor_name": 8, "doc_type": 0, "total_inr": 1, "gstin": 6, "payment_mode": 7}`
- Verified zero target-value corruption when OCR label noise (`G5TIN`, `T0tal`, `Invo1ce`, `Payrnent`) was injected.
- Verified mixed date formats (`DD/MM/YYYY`, `DD-MM-YYYY`, `DD-Mon-YYYY`, `DD.MM.YYYY`, `YYYY-MM-DD`) map deterministically to ISO `YYYY-MM-DD`.
- Verified Indian lakh/crore comma currency (`INR 1,42,850.50`, `₹ 48,200/-`, `Rs. ...`) parses cleanly to `float` `total_inr`.
