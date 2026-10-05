# CHAIR audit — evidence

Scorer: ground/eval/chair.py::chair_scores (frozen; extract_coco_objects COCO synonym table; gold = instances_val2014 objects saved with each prediction)

## backbone
| seed | n | dup ids | CHAIR_s (recomputed) | CHAIR_i | stored == recomputed | ckpt | max_new_tokens | git |
|---|---:|---:|---:|---:|:--:|---|---:|---|
| 0 | 500 | 0 | 31.6 | 16.0 | True | qwen2_5_vl_7b | 256 |  |
| 1 | 500 | 0 | 33.2 | 17.3 | True | qwen2_5_vl_7b | 256 |  |
| 2 | 500 | 0 | 35.4 | 17.1 | True | qwen2_5_vl_7b | 256 |  |
| 3 | 500 | 0 | 31.0 | 16.1 | True | qwen2_5_vl_7b | 256 |  |
| 4 | 500 | 0 | 35.6 | 17.2 | True | qwen2_5_vl_7b | 256 |  |

**mean ± SD (ddof=1), n=5: CHAIR_s 33.4 ± 2.1, CHAIR_i 16.8 ± 0.7**

## ground_gx23 (legacy summed conflict, v4.2.5; the runs the V-N1 diagnostic used)
| seed | n | dup ids | CHAIR_s (recomputed) | CHAIR_i | stored == recomputed | ckpt | max_new_tokens | git |
|---|---:|---:|---:|---:|:--:|---|---:|---|
| 0 | 500 | 0 | 31.8 | 15.7 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s0 | 256 |  |
| 1 | 500 | 0 | 30.8 | 17.2 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s1 | 256 |  |
| 2 | 500 | 0 | 35.6 | 18.0 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s2 | 256 |  |
| 3 | 500 | 0 | 29.2 | 15.2 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s3 | 256 |  |
| 4 | 500 | 0 | 34.4 | 16.7 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s4 | 256 |  |

**mean ± SD (ddof=1), n=5: CHAIR_s 32.4 ± 2.6, CHAIR_i 16.6 ± 1.1**

## ground_gx23c (Eq. 7 conflict, gamma_O=1, v4.2.6)
| seed | n | dup ids | CHAIR_s (recomputed) | CHAIR_i | stored == recomputed | ckpt | max_new_tokens | git |
|---|---:|---:|---:|---:|:--:|---|---:|---|
| 0 | 500 | 0 | 32.2 | 15.6 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s0 | 256 |  |
| 1 | 500 | 0 | 34.2 | 17.3 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s1 | 256 |  |
| 2 | 500 | 0 | 36.6 | 17.7 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s2 | 256 |  |
| 3 | 500 | 0 | 31.4 | 16.3 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s3 | 256 |  |
| 4 | 500 | 0 | 34.2 | 16.3 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s4 | 256 |  |

**mean ± SD (ddof=1), n=5: CHAIR_s 33.7 ± 2.0, CHAIR_i 16.6 ± 0.9**

## ground_gx23c8 (Eq. 7 conflict, gamma_O=8 DEV-selected; deployed v4.2.6/4.2.7)
| seed | n | dup ids | CHAIR_s (recomputed) | CHAIR_i | stored == recomputed | ckpt | max_new_tokens | git |
|---|---:|---:|---:|---:|:--:|---|---:|---|
| 0 | 500 | 0 | 30.0 | 16.8 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s0 | 256 |  |
| 1 | 500 | 0 | 33.6 | 19.1 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s1 | 256 |  |
| 2 | 500 | 0 | 34.6 | 18.4 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s2 | 256 |  |
| 3 | 500 | 0 | 32.8 | 17.5 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s3 | 256 |  |
| 4 | 500 | 0 | 32.8 | 17.4 | True | ground:/ceph_data/tahirahmad/GROUND_v2/checkpoints/gx23_s4 | 256 |  |

**mean ± SD (ddof=1), n=5: CHAIR_s 32.8 ± 1.7, CHAIR_i 17.8 ± 0.9**

## Transitions (backbone → GROUND, per seed; marginals checked against the recomputed CHAIR_s)
### vs ground_gx23 (legacy summed conflict, v4.2.5; the runs the V-N1 diagnostic used)
| seed | corrected | introduced | both | neither | sum | ids identical | gold identical | backbone CHAIR_s from marginal | GROUND CHAIR_s from marginal | marginals match |
|---|---:|---:|---:|---:|---:|:--:|:--:|---:|---:|:--:|
| 0 | 58 | 59 | 100 | 283 | 500 | True | True | 31.6 | 31.8 | True |
| 1 | 68 | 56 | 98 | 278 | 500 | True | True | 33.2 | 30.8 | True |
| 2 | 68 | 69 | 109 | 254 | 500 | True | True | 35.4 | 35.6 | True |
| 3 | 59 | 50 | 96 | 295 | 500 | True | True | 31.0 | 29.2 | True |
| 4 | 61 | 55 | 117 | 267 | 500 | True | True | 35.6 | 34.4 | True |
### vs ground_gx23c (Eq. 7 conflict, gamma_O=1, v4.2.6)
| seed | corrected | introduced | both | neither | sum | ids identical | gold identical | backbone CHAIR_s from marginal | GROUND CHAIR_s from marginal | marginals match |
|---|---:|---:|---:|---:|---:|:--:|:--:|---:|---:|:--:|
| 0 | 47 | 50 | 111 | 292 | 500 | True | True | 31.6 | 32.2 | True |
| 1 | 50 | 55 | 116 | 279 | 500 | True | True | 33.2 | 34.2 | True |
| 2 | 51 | 57 | 126 | 266 | 500 | True | True | 35.4 | 36.6 | True |
| 3 | 43 | 45 | 112 | 300 | 500 | True | True | 31.0 | 31.4 | True |
| 4 | 51 | 44 | 127 | 278 | 500 | True | True | 35.6 | 34.2 | True |
### vs ground_gx23c8 (Eq. 7 conflict, gamma_O=8 DEV-selected; deployed v4.2.6/4.2.7)
| seed | corrected | introduced | both | neither | sum | ids identical | gold identical | backbone CHAIR_s from marginal | GROUND CHAIR_s from marginal | marginals match |
|---|---:|---:|---:|---:|---:|:--:|:--:|---:|---:|:--:|
| 0 | 70 | 62 | 88 | 280 | 500 | True | True | 31.6 | 30.0 | True |
| 1 | 66 | 68 | 100 | 266 | 500 | True | True | 33.2 | 33.6 | True |
| 2 | 74 | 70 | 103 | 253 | 500 | True | True | 35.4 | 34.6 | True |
| 3 | 55 | 64 | 100 | 281 | 500 | True | True | 31.0 | 32.8 | True |
| 4 | 72 | 58 | 106 | 264 | 500 | True | True | 35.6 | 32.8 | True |

## Provenance search for 24.4

GROUND caption runs with CHAIR_s in [23.5, 25.5]: NONE

Other methods in that window: [('spin', 0, 24.2), ('spin', 2, 24.8), ('mplug_owl3_7b', 1, 23.6), ('spin', 4, 25.4), ('mplug_owl3_7b', 0, 24.2), ('mplug_owl3_7b', 2, 24.0), ('spin', 1, 25.0)]
