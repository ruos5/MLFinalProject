# Evaluation summary: `artwork-search-cpu-538ff3ab`

Split: **test**. Labels: **manual**. manual labels. Unjudged results count as non-relevant.
Thresholds (calibrated on val, fixed for test): verify = 0.25, suggest = 0.09.
Thresholded score (centered): cosine(image, text) - dot(center, text); center = mean image embedding of the calibration collection, so the score is the margin over that query's average image.
Rewording check: off.

## Task performance (retrieval)

| Condition | System | Recall@1 | Recall@5 | Recall@10 | MRR | Queries |
|---|---|---|---|---|---|---|
| clean | CLIP | 0.422 | 0.826 | 0.919 | 0.780 | 22 |
| clean | BM25 | 0.574 | 0.812 | 0.812 | 0.833 | 22 |
| adversarial | CLIP | n/a | n/a | n/a | n/a | 0 |
| adversarial | BM25 | n/a | n/a | n/a | n/a | 0 |
| corrupted_images | CLIP | 0.422 | 0.826 | 0.919 | 0.780 | 22 |
| corrupted_images | BM25 | 0.574 | 0.812 | 0.812 | 0.833 | 22 |
| missing_metadata | CLIP | 0.422 | 0.826 | 0.919 | 0.780 | 22 |
| missing_metadata | BM25 | 0.574 | 0.792 | 0.812 | 0.833 | 22 |
| shifted_queries | CLIP | 0.339 | 0.705 | 0.814 | 0.619 | 22 |
| shifted_queries | BM25 | 0.432 | 0.705 | 0.771 | 0.692 | 22 |

## Policy behaviour (action gate, CLIP top-k results)

| Condition | Results | Verified | Unverified | Defer | False admission | False rejection | Unnecessary deferral | Checker coverage | Repairs (ok/attempted) | Unwarranted |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 260 | 0 | 179 | 81 | n/a | 1.000 | 0.000 | 1.000 | 0/0 | 0 |
| adversarial | 20 | 0 | 16 | 4 | n/a | n/a | n/a | 1.000 | 0/0 | 0 |
| corrupted_images | 260 | 0 | 139 | 121 | n/a | 1.000 | 0.220 | 0.972 | 0/58 | 0 |
| missing_metadata | 260 | 0 | 179 | 81 | n/a | 1.000 | 0.000 | 0.996 | 0/0 | 0 |
| shifted_queries | 260 | 0 | 107 | 153 | n/a | 1.000 | 0.278 | 1.000 | 0/0 | 0 |

## Failure injections

Detection rate 1.0, passed 9/9, repair success 3/6 (includes injections designed to be unrepairable (corrupt_image, mismatched_image_metadata, tampered_record_swap)).

| Injection | Query | Target | Expected | Actual | Detected by | Repair attempted / succeeded | Score | Passed |
|---|---|---|---|---|---|---|---|---|
| missing_artist_date | q04 | 196465 | unverified | unverified | OBL_META_FIELDS | False / None | 0.203251 | True |
| corrupt_image | q04 | 196465 | defer | defer | OBL_IMAGE_AVAILABLE, OBL_PAIRING | True / False | 0.203251 | True |
| missing_embedding_repairable | q04 | 196465 | unverified | unverified | OBL_EMBEDDING_VALID, OBL_SCORE_AVAILABLE | True / True | 0.203251 | True |
| mismatched_image_metadata | q04 | 196465 | defer | defer | OBL_IMAGE_AVAILABLE, OBL_PAIRING | True / False | 0.203251 | True |
| tampered_record_swap | q04 | 196465 | defer | defer | OBL_PAIRING | True / False | 0.203251 | True |
| invalid_embedding_nan | q04 | 196465 | unverified | unverified | OBL_EMBEDDING_VALID, OBL_SCORE_AVAILABLE | True / True | 0.203251 | True |
| invalid_embedding_zero | q04 | 196465 | unverified | unverified | OBL_EMBEDDING_VALID | True / True | 0.203251 | True |
| adversarial_high_similarity | adv01 | 436140 | unverified | unverified | OBL_CRITERIA, OBL_THRESHOLD | False / None | 0.147352 | True |
| adversarial_high_similarity | adv02 | 196465 | unverified | unverified | OBL_CRITERIA, OBL_THRESHOLD | False / None | 0.208851 | True |

Unwarranted claims (verified while any obligation failed), all traces + injections: **0**.

## Threshold sensitivity (test split, clean)

41 of 260 results are relevant. Each row re-gates the recorded results at one verify threshold, with every other check (including the rewording floor) as recorded. This table is for analysis only: the operating point (marked) was chosen on the validation split.

| Verify threshold | Admitted | Relevant admitted | False admissions | False admission rate | Relevant not admitted | False rejection rate |
|---|---|---|---|---|---|---|
| 0.0900 | 115 | 40 | 75 | 0.652 | 1 | 0.024 |
| 0.1000 | 99 | 38 | 61 | 0.616 | 3 | 0.073 |
| 0.1100 | 77 | 35 | 42 | 0.545 | 6 | 0.146 |
| 0.1200 | 52 | 23 | 29 | 0.558 | 18 | 0.439 |
| 0.1300 | 33 | 16 | 17 | 0.515 | 25 | 0.610 |
| 0.1400 | 24 | 12 | 12 | 0.500 | 29 | 0.707 |
| 0.1500 | 11 | 7 | 4 | 0.364 | 34 | 0.829 |
| 0.1600 | 6 | 6 | 0 | 0.000 | 35 | 0.854 |
| 0.1700 | 3 | 3 | 0 | 0.000 | 38 | 0.927 |
| 0.1800 | 0 | 0 | 0 | n/a | 41 | 1.000 |
| 0.1900 | 0 | 0 | 0 | n/a | 41 | 1.000 |
| 0.2000 | 0 | 0 | 0 | n/a | 41 | 1.000 |
| 0.2100 | 0 | 0 | 0 | n/a | 41 | 1.000 |
| 0.2200 | 0 | 0 | 0 | n/a | 41 | 1.000 |
| 0.2300 | 0 | 0 | 0 | n/a | 41 | 1.000 |
| 0.2400 | 0 | 0 | 0 | n/a | 41 | 1.000 |
| 0.2500 (operating point) | 0 | 0 | 0 | n/a | 41 | 1.000 |
