# Reproduction levels

Concrete calls for Sandia, reduced 0D and steady hydraulics, including the required input schemas and installation build tools, are documented in [existing model examples](EXISTING_MODEL_EXAMPLES.md). The example wrappers call the previously accepted implementations without modifying them. Their CLI/syntax checks are separate from the previously passed 37-test suite and do not constitute another scientific evaluation.

The quick execution uses generated data only. It exercises preprocessing-shaped inputs, the actual four fixed-duration model/loss entries, three measured-response architectures, all five component paths, recursive predictions, independent metrics, output persistence and one synthetic engineering plot. Synthetic outputs are labelled and cannot substantiate a research result.

Unit tests independently check metric values, aggregation, zero reference variance, current signs, finite perturbation algebra, recurrent feedback, graph parameter counts, gradients, clipping and irregular queries. They do not retrain paper models. The release preparation also compares original/portable model functions on common synthetic inputs and independently checks retained frozen statistics privately. Such private checks do not grant public access to those arrays.

The dependency file records the original core versions. The actually tested clean environment, command receipts and scope are provided with the release acceptance evidence. Compatibility on other operating systems and bit-level cross-machine determinism are not claimed. Use a new workspace per invocation of the smoke chain. Command help is available for all scientific entry points; data-dependent formal operations remain conditional on lawful input access.

Restricted self-built source data, initialization/checkpoint weights and derived results are excluded. Third-party raw datasets are obtained from original sources and are not relicensed by this repository. Full-data reproduction is therefore not publicly verified merely by installation or a synthetic smoke pass. Final article/SM copyright and availability are separate from software licensing.

The reference pandas environment also had Bottleneck 1.3.5 and numexpr 2.8.4. They are pinned explicitly: pandas can otherwise select a different standard-deviation reduction backend, causing tiny float64 normalization differences even when the raw values and float32 training windows agree. Sandia observation CSV readback is preserved before fitting normalization.

The tested clean environment uses Windows and Python 3.10.9 with system site packages disabled. `requirements-tested-lock.txt` records its installed dependency versions, excluding the research package itself. The original core versions are retained; this lock also records the actual newly resolved transitive versions. The 37-test suite and synthetic chain passed locally. Public fresh-clone and archive readback remain separate publication checks.
