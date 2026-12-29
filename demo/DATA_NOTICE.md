# Educational, non-commercial data excerpt

**Source:** Amazon-PQA, Amazon Open Data Registry, accessed 2026-12-29.
- Dataset: https://registry.opendata.aws/amazon-pqa/
- Upstream notice & documentation: https://amazon-pqa.s3.amazonaws.com/readme.txt
- Registry license: [CDLA-Permissive-1.0](https://cdla.dev/permissive-1-0/).

Upstream notice (retained as required):

> Permission to make digital or hard copies of part or all of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation below. Copyrights for third-party components of this work must be honored. For all other uses, contact the owner/author(s). Copyright held by the owner/author(s).

**Citation:** Ohad Rozen, David Carmel, Avihai Mejer, Vitaly Mirkis, and Yftah Ziser. 2021. Answering Product-Questions by Utilizing Questions from Other Contextually Similar Products. Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, pp. 242–253. Association for Computational Linguistics. https://aclanthology.org/2021.naacl-main.23/

**Changes:** ProductSense AI selects a small set of short product-related customer Q&A pairs, cleans and aligns them, and provides Bengali machine translations generated using NLLB-200 distilled 600M (https://huggingface.co/facebook/nllb-200-distilled-600M; [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)). This is a modified educational excerpt of the prepared data, not a raw Amazon dataset or professionally verified translations. Obvious contact details/links and automatically flagged translations were excluded. No affiliation or endorsement by the manufacturers or data provider is implied.

The public project is a non-commercial academic demonstration, not a commercial shopping assistant. Use the original customer answers and their translated counterparts critically; they are historical and may be inaccurate. Full prepared customer data, source archives, neural checkpoints and word-vocabulary classifier remain private to avoid broad redistribution and contact-data exposure. For use beyond classroom/personal scope, consult the upstream provider. The published TF-IDF transformer contains only learned character n-gram statistics (not raw records).
