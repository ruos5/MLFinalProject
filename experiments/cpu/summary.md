# Evaluation summary: `artwork-search-cpu-6f4b95de`

Split: **test**. Labels: **draft**. DRAFT labels (source=draft_auto, pooled from CLIP and BM25 top-10): metrics are provisional and biased toward the two systems. Unjudged results count as non-relevant.
Thresholds (calibrated on val, fixed for test): verify = 0.3425, suggest = 0.28.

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
| clean | 260 | 4 | 151 | 105 | 0.250 | 0.955 | 0.136 | 1.000 | 0/0 | 0 |
| adversarial | 20 | 0 | 11 | 9 | n/a | 1.000 | 0.000 | 1.000 | 0/0 | 0 |
| corrupted_images | 260 | 4 | 115 | 141 | 0.250 | 0.955 | 0.318 | 0.968 | 0/58 | 0 |
| missing_metadata | 260 | 4 | 151 | 105 | 0.250 | 0.955 | 0.136 | 0.996 | 0/0 | 0 |
| shifted_queries | 260 | 4 | 132 | 124 | 0.250 | 0.944 | 0.259 | 1.000 | 0/0 | 0 |

## Failure injections

Detection rate 1.0, passed 9/9, repair success 3/6 (includes injections designed to be unrepairable (corrupt_image, mismatched_image_metadata, tampered_record_swap)).

| Injection | Query | Target | Expected | Actual | Detected by | Repair attempted / succeeded | Score | Passed |
|---|---|---|---|---|---|---|---|---|
| missing_artist_date | q10 | 203342 | unverified | unverified | OBL_META_FIELDS | False / None | 0.384186 | True |
| corrupt_image | q10 | 203342 | defer | defer | OBL_IMAGE_AVAILABLE, OBL_PAIRING | True / False | 0.384186 | True |
| missing_embedding_repairable | q10 | 203342 | verified | verified | OBL_EMBEDDING_VALID, OBL_SCORE_AVAILABLE, OBL_THRESHOLD | True / True | 0.384186 | True |
| mismatched_image_metadata | q10 | 203342 | defer | defer | OBL_IMAGE_AVAILABLE, OBL_PAIRING | True / False | 0.384186 | True |
| tampered_record_swap | q10 | 203342 | defer | defer | OBL_PAIRING | True / False | 0.384186 | True |
| invalid_embedding_nan | q10 | 203342 | verified | verified | OBL_EMBEDDING_VALID, OBL_SCORE_AVAILABLE, OBL_THRESHOLD | True / True | 0.384186 | True |
| invalid_embedding_zero | q10 | 203342 | verified | verified | OBL_EMBEDDING_VALID, OBL_THRESHOLD | True / True | 0.384186 | True |
| adversarial_high_similarity | adv01 | 436140 | unverified | unverified | OBL_CRITERIA, OBL_THRESHOLD | False / None | 0.325001 | True |
| adversarial_high_similarity | adv02 | 196465 | unverified | unverified | OBL_CRITERIA | False / None | 0.368117 | True |

Unwarranted claims (verified while any obligation failed), all traces + injections: **0**.

## Threshold sensitivity (test split, clean)

66 of 260 results are relevant. Each row re-gates the recorded results at one verify threshold. This table is for analysis only: the operating point (marked) was chosen on the validation split.

| Verify threshold | Admitted | Relevant admitted | False admissions | False admission rate | Relevant not admitted | False rejection rate |
|---|---|---|---|---|---|---|
| 0.2800 | 119 | 57 | 62 | 0.521 | 9 | 0.136 |
| 0.2900 | 92 | 47 | 45 | 0.489 | 19 | 0.288 |
| 0.3000 | 70 | 42 | 28 | 0.400 | 24 | 0.364 |
| 0.3100 | 41 | 27 | 14 | 0.342 | 39 | 0.591 |
| 0.3200 | 21 | 16 | 5 | 0.238 | 50 | 0.758 |
| 0.3300 | 10 | 8 | 2 | 0.200 | 58 | 0.879 |
| 0.3400 | 5 | 3 | 2 | 0.400 | 63 | 0.955 |
| 0.3425 (operating point) | 4 | 3 | 1 | 0.250 | 63 | 0.955 |
| 0.3500 | 2 | 1 | 1 | 0.500 | 65 | 0.985 |
| 0.3600 | 1 | 1 | 0 | 0.000 | 65 | 0.985 |
| 0.3700 | 1 | 1 | 0 | 0.000 | 65 | 0.985 |
| 0.3800 | 0 | 0 | 0 | n/a | 66 | 1.000 |
| 0.3900 | 0 | 0 | 0 | n/a | 66 | 1.000 |
| 0.4000 | 0 | 0 | 0 | n/a | 66 | 1.000 |
