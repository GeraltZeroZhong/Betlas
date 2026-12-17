# Betlas v1.1.1 inference models

All five models use the same 136 geometric descriptors. The barrel-wall strand counter also uses 16 layer-radial measurements. Choose the task name below in `betlas predict`, `predict_structure` or `predict_features`.

| Task | Input | Prediction |
| --- | --- | --- |
| `architecture` | Mainly Beta domain | One of 21 CATH architecture codes |
| `topology` | Mainly Beta domain | One of 244 CATH topology codes |
| `solenoid` | Domain | Solenoid or non-solenoid |
| `barrel` | Chain | Geometric β-barrel or non-barrel |
| `barrel-strands` | Barrel chain | Number of strands in the barrel wall |

The first prediction downloads and verifies the task's JSON checkpoint. Use `betlas checkpoints install all` to cache all five before working offline. For a local mirror, add `--base-url /path/to/release-assets`. Use the same `--cache-dir` for installation, listing and prediction.

```bash
betlas predict architecture --structure protein.cif --chain A --residue-ranges 10-180:A
betlas predict topology --features domains.csv --out topology.json
betlas predict solenoid --structure protein.cif --chain A --residue-ranges 10-180:A
betlas predict barrel --structure protein.cif --chain A
betlas predict barrel-strands --structure protein.cif --chain A
```

## CATH architecture

`betlas-architecture-v1.1.1.json` predicts the overall arrangement of secondary structures in a CATH 4.4 Mainly Beta domain. Its 21 architecture classes include one represented by a single training domain. Read the `prediction` column as text to preserve distinct codes such as `2.10` and `2.100`.

## CATH topology

`betlas-topology-v1.1.1.json` predicts a finer structural class that also reflects connectivity. Of the 244 topology classes, 64 have only one training domain. The classifier scores all 244 classes independently of the architecture prediction. The parent architecture in the topology code may therefore differ from the architecture classifier's output.

Both CATH models use multinomial logistic regression fitted to 8,217 of 8,232 CATH 4.4 Mainly Beta S35 representatives. Thirteen domains lacked β segments and two failed annotation or mapping. Each fit used median imputation, standardisation, L2 regularisation with C=1 and inverse class frequencies normalised to mean one. The predicted class is the one with the highest softmax score. Each classifier assigns eligible domains to a known class even if the fold is unfamiliar. Treat predictions for sparsely represented classes with particular caution.

## Solenoid recognition

`betlas-solenoid-v1.1.1.json` is a binary logistic-regression model fitted to 8,231 domains with available measurements from a planned 8,232-domain CATH cohort. The fitted set contains 151 positive and 8,080 negative domains. The target is a CATH solenoid architecture proxy. Median imputation and standard scaling precede balanced logistic regression with C=1 and a 0.5 decision threshold. The model is intended for a selected protein domain with suitable secondary-structure annotations.

## Geometric barrel recognition

`betlas-barrel-v1.1.1.json` is a binary logistic-regression model fitted to 1,525 chains with available measurements from a planned 1,529-chain reviewed cohort. The fitted set contains 466 positive and 1,059 negative chains. The target describes geometric beta-barrel organisation. Median imputation and standard scaling precede balanced logistic regression with C=1 and a 0.5 decision threshold. The intended input is a selected protein chain with suitable secondary-structure annotations.

## Barrel-wall strand counting

`betlas-barrel-strands-v1.1.1.json` is a multiclass CatBoost model fitted to 504 labelled chains using the current 136 descriptors and 16 barrel-specific layer-radial measurements. It contains 500 symmetric trees, with maximum depth 6 and learning rate 0.03. Non-applicable numerical measurements within successfully processed structures are filled with zero. Predictions select among 8, 10, 12, 14, 16, 18 and 22 barrel-wall strands. Apply this model to structures identified as geometric barrels by the recognition model or independent evidence.

## Structure measurement contract

For CATH architecture and topology, DSSP annotates the full coordinate model before Betlas selects the domain. Specify author residue ranges for a domain within a chain. Omit ranges for a single-domain chain. For precomputed features, use one domain per row and the same annotation context. Rows marked as failed or lacking β strands return `unavailable`.

For solenoid recognition, select the domain, including all of its discontinuous sequence segments, before DSSP annotation. For geometric-barrel recognition, select the author chain before DSSP annotation. This gives each selected object its own secondary-structure context.

Barrel-wall counting obtains the 136 geometric measurements from DSSP annotation of the complete selected coordinate model and then selects the requested author chain. Its 16 layer-radial measurements use the native stave analysis with that same author chain and full-model source, default measurement settings and explicit ungated measurement. The trained layer-radial block is distinct from the barrel-detection feature block.

Coordinates, author residue numbers, insertion codes and chain identity must be preserved through selection. Solenoid and barrel recognition accept a successfully measured structure with no beta segments. The count and applicability descriptors carry that information. Structure prediction raises an error if annotation fails or the requested chain is absent.

Training annotations used DSSP 4.6.1 for CATH classification and solenoid domains and DSSP 4.5.3 for geometric-barrel chains. The counting geometry used DSSP 4.2.2 with corrected sheet and ladder identifier writing; its native layer-radial measurement also used DSSP 4.2.2. The release interface recommends DSSP 4.6.1 and records the actual version used. Annotation versions can change strand boundaries and pairing, and consequently change model inputs. Task inference requires the DSSP procedure described above, including when the source file contains deposited secondary-structure annotations.

## Interpretation and evaluation

The deployment models are fitted using each task's eligible training cohort. Published cross-validation estimates describe separately fitted evaluation models. Logistic probabilities and multiclass scores express model confidence under the training distribution. Assess performance on representative labelled structures when applying the models to a new structural population.

The inference interface preserves feature order, imputation or zero-fill rules, and secondary-structure measurement requirements. Refer to the Betlas command help for structure selection and annotation options.
