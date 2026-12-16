# Evaluation summary: `artwork-search-cpu-efa78bdc`

Split: **test**. Labels: **draft**. DRAFT labels (source=draft_auto, pooled from CLIP and BM25 top-10): metrics are provisional and biased toward the two systems. Unjudged results count as non-relevant.
Thresholds (calibrated on val, fixed for test): verify = 0.14, suggest = 0.085.
Thresholded score (centered): cosine(image, text) - dot(center, text); center = mean image embedding of the calibration collection, so the score is the margin over that query's average image.

## Task performance (retrieval)

| Condition | System | Recall@1 | Recall@5 | Recall@10 | MRR | Queries |
|---|---|---|---|---|---|---|
| clean | CLIP | 0.415 | 0.754 | 0.949 | 0.953 | 25 |
| clean | BM25 | 0.355 | 0.710 | 0.867 | 0.887 | 25 |
| adversarial | CLIP | 0.000 | 1.000 | 1.000 | 0.500 | 1 |
| adversarial | BM25 | 0.000 | 1.000 | 1.000 | 0.333 | 1 |
| corrupted_images | CLIP | 0.415 | 0.754 | 0.949 | 0.953 | 25 |
| corrupted_images | BM25 | 0.355 | 0.710 | 0.867 | 0.887 | 25 |
| missing_metadata | CLIP | 0.415 | 0.754 | 0.949 | 0.953 | 25 |
| missing_metadata | BM25 | 0.345 | 0.694 | 0.837 | 0.873 | 25 |
| shifted_queries | CLIP | 0.356 | 0.655 | 0.809 | 0.818 | 25 |
| shifted_queries | BM25 | 0.287 | 0.591 | 0.737 | 0.784 | 25 |

## Policy behaviour (action gate, CLIP top-k results)

| Condition | Results | Verified | Unverified | Defer | False admission | False rejection | Unnecessary deferral | Checker coverage | Repairs (ok/attempted) | Unwarranted |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 260 | 26 | 168 | 66 | 0.269 | 0.712 | 0.076 | 1.000 | 0/0 | 0 |
| adversarial | 20 | 0 | 17 | 3 | n/a | 1.000 | 0.000 | 1.000 | 0/0 | 0 |
| corrupted_images | 260 | 23 | 126 | 111 | 0.261 | 0.742 | 0.288 | 0.968 | 0/58 | 0 |
| missing_metadata | 260 | 22 | 172 | 66 | 0.273 | 0.758 | 0.076 | 0.996 | 0/0 | 0 |
| shifted_queries | 260 | 12 | 108 | 140 | 0.250 | 0.833 | 0.389 | 1.000 | 0/0 | 0 |

## Failure injections

Detection rate 1.0, passed 9/9, repair success 3/6 (includes injections designed to be unrepairable (corrupt_image, mismatched_image_metadata, tampered_record_swap)).

| Injection | Query | Target | Expected | Actual | Detected by | Repair attempted / succeeded | Score | Passed |
|---|---|---|---|---|---|---|---|---|
| missing_artist_date | q04 | 196465 | unverified | unverified | OBL_META_FIELDS | False / None | 0.203251 | True |
| corrupt_image | q04 | 196465 | defer | defer | OBL_IMAGE_AVAILABLE, OBL_PAIRING | True / False | 0.203251 | True |
| missing_embedding_repairable | q04 | 196465 | verified | verified | OBL_EMBEDDING_VALID, OBL_SCORE_AVAILABLE, OBL_THRESHOLD | True / True | 0.203251 | True |
| mismatched_image_metadata | q04 | 196465 | defer | defer | OBL_IMAGE_AVAILABLE, OBL_PAIRING | True / False | 0.203251 | True |
| tampered_record_swap | q04 | 196465 | defer | defer | OBL_PAIRING | True / False | 0.203251 | True |
| invalid_embedding_nan | q04 | 196465 | verified | verified | OBL_EMBEDDING_VALID, OBL_SCORE_AVAILABLE, OBL_THRESHOLD | True / True | 0.203251 | True |
| invalid_embedding_zero | q04 | 196465 | verified | verified | OBL_EMBEDDING_VALID, OBL_THRESHOLD | True / True | 0.203251 | True |
| adversarial_high_similarity | adv01 | 436140 | unverified | unverified | OBL_CRITERIA | False / None | 0.147352 | True |
| adversarial_high_similarity | adv02 | 196465 | unverified | unverified | OBL_CRITERIA | False / None | 0.208851 | True |

Unwarranted claims (verified while any obligation failed), all traces + injections: **0**.

## Threshold sensitivity (test split, clean)

66 of 260 results are relevant. Each row re-gates the recorded results at one verify threshold. This table is for analysis only: the operating point (marked) was chosen on the validation split.

| Verify threshold | Admitted | Relevant admitted | False admissions | False admission rate | Relevant not admitted | False rejection rate |
|---|---|---|---|---|---|---|
| 0.0850 | 147 | 61 | 86 | 0.585 | 5 | 0.076 |
| 0.0950 | 132 | 58 | 74 | 0.561 | 8 | 0.121 |
| 0.1050 | 101 | 46 | 55 | 0.545 | 20 | 0.303 |
| 0.1150 | 73 | 38 | 35 | 0.479 | 28 | 0.424 |
| 0.1250 | 48 | 30 | 18 | 0.375 | 36 | 0.545 |
| 0.1350 | 32 | 23 | 9 | 0.281 | 43 | 0.651 |
| 0.1400 (operating point) | 26 | 19 | 7 | 0.269 | 47 | 0.712 |
| 0.1450 | 17 | 12 | 5 | 0.294 | 54 | 0.818 |
| 0.1550 | 9 | 7 | 2 | 0.222 | 59 | 0.894 |
| 0.1650 | 4 | 4 | 0 | 0.000 | 62 | 0.939 |
| 0.1750 | 1 | 1 | 0 | 0.000 | 65 | 0.985 |
| 0.1850 | 0 | 0 | 0 | n/a | 66 | 1.000 |
| 0.1950 | 0 | 0 | 0 | n/a | 66 | 1.000 |
| 0.2050 | 0 | 0 | 0 | n/a | 66 | 1.000 |
| 0.2150 | 0 | 0 | 0 | n/a | 66 | 1.000 |
| 0.2250 | 0 | 0 | 0 | n/a | 66 | 1.000 |
| 0.2350 | 0 | 0 | 0 | n/a | 66 | 1.000 |
| 0.2450 | 0 | 0 | 0 | n/a | 66 | 1.000 |
