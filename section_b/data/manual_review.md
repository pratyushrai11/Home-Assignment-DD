# Manual review of 100 rows (Section B dataset)

Reviewed by reading every row's full text against its six labels (40 train, 30 val, 30 test; random sample,
seed 7; `review_sample.jsonl`). Reviewer: Claude (AI assistant) on 12 Dec 2026 - please spot-check some rows yourself.

For each row I checked: doc_type matches the printed title (or null when no title/type cue); payment_mode
matches the printed payment line (or null when none is printed); vendor_name is the supplier, not the buyer;
gstin is the supplier's (buyer GSTIN ignored), normalised without spaces; invoice_date is the document date
(not PO date, due date or 'against invoice dated'), converted correctly from dd/mm/yy, Hindi month names etc.;
total_inr is the grand total after round-off (not taxable value or tax), with Indian/space grouping parsed.

## Issues found and fixed (the data was regenerated after each fix and the sample re-read)

1. **Label rule (12 rows in all splits):** when a document had no title, doc_type was null even if the number
   label said 'Credit Note No' / 'Debit Note No' / 'Challan No'. The type *is* in the text, so the label is now
   that type (train 9, val 1, test 2 rows changed; texts unchanged).
2. **Realism:** item-line amounts did not add up to the taxable value. Items are now generated to sum exactly
   (checked automatically for all 937 documents that have item lines).
3. **Realism:** document numbers and 'against invoice' numbers used the calendar year instead of the Indian
   financial year (April-March) in the FY part (e.g. INV/25-26 for a January 2025 date). Fixed.

Known, accepted ambiguity: the Hindi label 'चालान सं.' (challan no.) is used as a generic number label on all
document types, so on its own it is not treated as a delivery-challan cue.

## Result

After the fixes, all 100 reviewed rows have correct labels.

| # | id | doc_type | payment_mode | null fields | verdict / note |
|---|---|---|---|---|---|
| 1 | train-00664 | tax_invoice | cheque | - | OK |
| 2 | train-00309 | debit_note | cheque | gstin, total_inr | OK; total null: no total line printed (sub total + IGST + round-off only) - correct to leave null |
| 3 | train-00809 | debit_note | cash | - | OK |
| 4 | train-01334 | debit_note | cash | total_inr | OK |
| 5 | train-00099 | delivery_challan | None | payment_mode | OK; payment_mode null, delivery challan |
| 6 | train-00149 | proforma_invoice | neft | - | OK |
| 7 | train-01098 | debit_note | credit | - | OK |
| 8 | train-00193 | credit_note | credit | gstin | OK |
| 9 | train-00749 | debit_note | None | payment_mode, gstin | OK |
| 10 | train-01194 | debit_note | None | payment_mode, gstin | OK |
| 11 | train-00119 | credit_note | cheque | total_inr | OK; total null although taxable + IGST are printed - correct (the total itself is not in the text) |
| 12 | train-01040 | credit_note | None | payment_mode, gstin | OK; payment_mode null; credit note - 'Credit' only appears in the title, not as payment mode |
| 13 | train-00440 | credit_note | upi | - | OK; UPI written in Devanagari + Latin; total in Indian grouping 9,07,402.87 |
| 14 | train-00077 | credit_note | None | payment_mode | OK |
| 15 | train-00177 | bill_of_supply | credit | - | OK |
| 16 | train-00889 | proforma_invoice | None | payment_mode | OK |
| 17 | train-00857 | None | neft | doc_type | OK |
| 18 | train-00144 | delivery_challan | upi | total_inr | OK; total null; 'For <vendor>' signature repeats the vendor name |
| 19 | train-00493 | proforma_invoice | None | payment_mode | OK |
| 20 | train-00186 | delivery_challan | None | payment_mode | OK |
| 21 | train-01129 | proforma_invoice | rtgs | - | OK |
| 22 | train-00870 | debit_note | None | payment_mode | OK |
| 23 | train-00122 | delivery_challan | cheque | - | OK |
| 24 | train-01159 | proforma_invoice | None | payment_mode, gstin, total_inr | OK; gstin null: only the buyer's GSTIN is printed (distractor) |
| 25 | train-00254 | bill_of_supply | None | payment_mode | OK |
| 26 | train-00458 | delivery_challan | credit | - | OK |
| 27 | train-01292 | bill_of_supply | upi | - | OK |
| 28 | train-01285 | proforma_invoice | neft | vendor_name | OK |
| 29 | train-00127 | credit_note | None | payment_mode | OK |
| 30 | train-01182 | credit_note | credit | total_inr | OK |
| 31 | train-01200 | debit_note | upi | - | OK |
| 32 | train-00813 | None | cheque | doc_type | OK; doc_type null: no title and generic 'Inv. No.' label |
| 33 | train-00102 | tax_invoice | cheque | - | OK |
| 34 | train-00453 | credit_note | cheque | - | OK |
| 35 | train-00096 | tax_invoice | upi | - | OK |
| 36 | train-01141 | tax_invoice | None | payment_mode | OK |
| 37 | train-00273 | None | rtgs | doc_type | OK; doc_type null: no title; GSTIN printed with spaces -> normalised |
| 38 | train-00594 | bill_of_supply | credit | - | OK |
| 39 | train-00859 | tax_invoice | None | payment_mode | OK |
| 40 | train-00296 | debit_note | cheque | gstin | OK |
| 41 | val-00139 | proforma_invoice | rtgs | - | OK |
| 42 | val-00031 | debit_note | neft | invoice_date | OK; invoice_date null: only 'Against Invoice ... dated' and PO date are printed (distractors) |
| 43 | val-00147 | tax_invoice | cheque | vendor_name | OK |
| 44 | val-00079 | delivery_challan | neft | - | OK |
| 45 | val-00144 | delivery_challan | neft | - | OK |
| 46 | val-00175 | tax_invoice | upi | - | OK |
| 47 | val-00047 | tax_invoice | rtgs | gstin, total_inr | OK |
| 48 | val-00027 | tax_invoice | upi | invoice_date | OK; invoice_date null: only due date printed |
| 49 | val-00149 | debit_note | rtgs | - | OK |
| 50 | val-00198 | proforma_invoice | rtgs | - | OK |
| 51 | val-00164 | proforma_invoice | cash | - | OK |
| 52 | val-00049 | credit_note | cash | gstin | OK; FOUND ISSUE: no title but 'Credit Note No' printed; label was null -> generator rule changed, now credit_note |
| 53 | val-00096 | tax_invoice | None | payment_mode, gstin | OK |
| 54 | val-00025 | delivery_challan | rtgs | - | OK |
| 55 | val-00141 | tax_invoice | upi | - | OK |
| 56 | val-00183 | bill_of_supply | cheque | invoice_date | OK; invoice_date null; total 842 630.00 printed with space grouping |
| 57 | val-00017 | delivery_challan | neft | - | OK |
| 58 | val-00145 | credit_note | None | payment_mode | OK |
| 59 | val-00016 | proforma_invoice | credit | - | OK |
| 60 | val-00159 | debit_note | None | payment_mode | OK |
| 61 | val-00053 | credit_note | None | payment_mode | OK |
| 62 | val-00128 | debit_note | neft | - | OK |
| 63 | val-00195 | proforma_invoice | upi | total_inr | OK |
| 64 | val-00137 | credit_note | credit | - | OK |
| 65 | val-00110 | tax_invoice | rtgs | gstin, invoice_date | OK; gstin and invoice_date both null; buyer GSTIN present |
| 66 | val-00081 | bill_of_supply | cash | - | OK |
| 67 | val-00120 | proforma_invoice | None | payment_mode | OK |
| 68 | val-00150 | delivery_challan | cash | - | OK |
| 69 | val-00117 | delivery_challan | cheque | - | OK |
| 70 | val-00093 | delivery_challan | upi | gstin | OK |
| 71 | test-00077 | proforma_invoice | cheque | total_inr | OK |
| 72 | test-00064 | None | upi | doc_type, gstin | OK; doc_type null; Hindi 'चालान सं.' is used as a generic number label in all doc types, so not a doc-type cue |
| 73 | test-00047 | tax_invoice | cash | total_inr | OK |
| 74 | test-00179 | proforma_invoice | upi | - | OK |
| 75 | test-00063 | debit_note | cheque | - | OK |
| 76 | test-00021 | debit_note | neft | - | OK |
| 77 | test-00148 | bill_of_supply | cash | - | OK |
| 78 | test-00200 | tax_invoice | cash | - | OK |
| 79 | test-00135 | delivery_challan | rtgs | gstin | OK |
| 80 | test-00127 | bill_of_supply | upi | - | OK |
| 81 | test-00088 | credit_note | neft | - | OK |
| 82 | test-00187 | None | cheque | doc_type | OK; doc_type null: no title, generic label |
| 83 | test-00115 | delivery_challan | rtgs | - | OK |
| 84 | test-00074 | tax_invoice | cheque | total_inr | OK |
| 85 | test-00156 | credit_note | neft | - | OK |
| 86 | test-00019 | bill_of_supply | cash | - | OK |
| 87 | test-00031 | delivery_challan | rtgs | - | OK |
| 88 | test-00132 | debit_note | upi | - | OK |
| 89 | test-00108 | debit_note | rtgs | - | OK |
| 90 | test-00043 | credit_note | None | payment_mode | OK |
| 91 | test-00190 | credit_note | rtgs | - | OK |
| 92 | test-00039 | credit_note | neft | - | OK |
| 93 | test-00126 | delivery_challan | upi | - | OK |
| 94 | test-00182 | bill_of_supply | cheque | - | OK |
| 95 | test-00011 | bill_of_supply | None | payment_mode, invoice_date | OK; invoice_date null (no date of any kind printed) |
| 96 | test-00172 | proforma_invoice | cheque | - | OK |
| 97 | test-00020 | debit_note | None | payment_mode | OK |
| 98 | test-00143 | proforma_invoice | cheque | - | OK |
| 99 | test-00147 | delivery_challan | None | payment_mode | OK |
| 100 | test-00081 | bill_of_supply | neft | - | OK |
