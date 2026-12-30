# Published Research Comparison: SciTLDR

This note places our fine-tuned FLAN-T5-small system alongside the published results reported in the original SciTLDR paper.

## Benchmark comparison

All ROUGE values below are reported as percentages (F1).

| Model / system | Input | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---:|---:|---:|
| BART (Cachola et al., 2020) | Abstract | 43.3 | 20.8 | 35.0 |
| CATTS (Cachola et al., 2020) | Abstract | 43.8 | 20.9 | 35.5 |
| CATTS (Cachola et al., 2020) | Abstract + Introduction + Conclusion | 44.9 | 22.6 | 37.3 |
| **Our fine-tuned FLAN-T5-small** | **Abstract** | **43.80** | **22.77** | **36.99** |

**Our system:** `google/flan-t5-small`, fine-tuned for five epochs on SciTLDR-A. The input is the abstract with the task prefix `Generate a concise research highlight:`. The test evaluation contains 618 papers.

## How to interpret the comparison

- The BART and CATTS rows are reported in Table 3 of Cachola et al. (2020), *TLDR: Extreme Summarization of Scientific Documents*.
- CATTS uses paper-title generation as an auxiliary training signal. The abstract + introduction + conclusion row uses more source context than our abstract-only system, so it is not an input-matched comparison.
- Our evaluation code selects the reference with the highest F1 separately for each ROUGE metric for each paper, then macro-averages the per-paper scores across the 618 test examples.
- The original paper also reports maximum ROUGE over multiple references. However, the reference pools and experimental setups are not guaranteed to be identical: our experiment uses the SciTLDR-A author-abstract split, while the original work studies the broader multi-target SciTLDR dataset. Tokenization, preprocessing, and implementation details may also differ.

**Therefore, treat this table as a literature benchmark context, not as a controlled head-to-head experiment or proof that our system outperforms the published method.** The fairest controlled result in our project remains the comparison between our pretrained FLAN-T5-small baseline and our fine-tuned checkpoint, evaluated on the same 618 examples with the same evaluation code.

## Our controlled baseline comparison

| Metric | Pretrained FLAN-T5-small | Fine-tuned FLAN-T5-small | Absolute gain |
|---|---:|---:|---:|
| ROUGE-1 F1 | 38.02 | **43.80** | +5.78 |
| ROUGE-2 F1 | 17.98 | **22.77** | +4.79 |
| ROUGE-L F1 | 30.67 | **36.99** | +6.32 |

## Primary reference

Cachola, I., Lo, K., Cohan, A., and Weld, D. (2020). “TLDR: Extreme Summarization of Scientific Documents.” *Findings of the Association for Computational Linguistics: EMNLP 2020*, pp. 4766–4777.

- ACL Anthology: https://aclanthology.org/2020.findings-emnlp.428/
- Paper PDF: https://aclanthology.org/2020.findings-emnlp.428.pdf
- Official dataset and code: https://github.com/allenai/scitldr
