# Writer Retrieval using VLAD

This project implements a writer identification system using VLAD (Vector of Locally Aggregated Descriptors).

## Features
- Codebook generation using K-Means
- VLAD encoding
- Power normalization
- Exemplar SVM
- Evaluation using mAP

## Results

| Method              | Top-1 Accuracy | mAP   |
|---------------------|---------------|-------|
| VLAD (Baseline)     | 0.799         | 0.606 |
| VLAD + Power Norm   | 0.814         | 0.622 |
| VLAD + Exemplar SVM | 0.885         | 0.746 |

## Notes
Dataset and labels are not included due to licensing restrictions.