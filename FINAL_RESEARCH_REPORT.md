\# FAKE SOCIAL INTELLIGENCE V3

\## A Machine Learning Research Prototype for Fake Social Media Account Detection



\*\*Project Type:\*\* Research and Development Prototype  

\*\*Platforms Studied:\*\* Instagram and X (formerly Twitter)  

\*\*Implementation Language:\*\* Python 3.12  

\*\*Primary Model:\*\* XGBoost with Sigmoid Probability Calibration  

\*\*Report Date:\*\* 28 December 2026



\---



\# Abstract



The growth of social media platforms has increased the importance of identifying potentially inauthentic accounts. Such accounts may be associated with spam, manipulation, automated activity, or misleading online behaviour. This project presents Fake Social Intelligence v3, a machine-learning research prototype for studying account-level characteristics associated with potentially fake social media profiles.



The prototype implements a structured workflow covering dataset validation, preprocessing, exploratory analysis, machine-learning model development, probability calibration, threshold selection, robustness evaluation, feature analysis, and prediction generation.



Separate experiments were conducted using an Instagram dataset and an X dataset. The Instagram dataset contained 1,194 original records, reduced to 1,165 after removing 29 exact duplicate rows. Nine numerical features were used to develop an experimental XGBoost classifier. The final model uses sigmoid probability calibration and a provisional decision threshold.



The X dataset was evaluated separately. Its timestamp and row-order patterns raised concerns about possible collection or class-assembly effects. Consequently, its results are treated as exploratory rather than as evidence of reliable generalization.



The project demonstrates a complete experimental machine-learning pipeline while documenting important limitations involving dataset provenance, label definitions, account identifiers, and independent external validation.



\*\*Keywords:\*\* Fake Account Detection, Machine Learning, XGBoost, Social Media Analysis, Probability Calibration, Feature Engineering, Model Evaluation.



\---



\# 1. Introduction



Social media platforms allow users to communicate, share information, and interact with large online communities. However, these platforms may also contain accounts that are inauthentic or engage in suspicious activities.



Identifying potentially fake accounts is a challenging classification problem because genuine and suspicious accounts can share similar characteristics. For example, a genuine new account may have few followers, limited posts, or an incomplete profile. Therefore, individual profile characteristics cannot independently establish whether an account is fake.



Machine learning can help study patterns across multiple profile characteristics. A model can learn statistical relationships from labelled datasets and generate scores that support further investigation.



Fake Social Intelligence v3 was developed as an experimental framework to investigate these relationships using platform-specific datasets and multiple evaluation techniques.



\## 1.1 Problem Statement



The main problem addressed by this project is the development of a machine-learning workflow that analyses available social media profile features and estimates whether a profile belongs to the positive class represented in a labelled dataset.



The project also addresses the need for careful evaluation, including:

\- Class imbalance.

\- Probability calibration.

\- Classification threshold selection.

\- Model robustness.

\- Persistent classification errors.

\- Dataset ordering and potential leakage.

\- Platform-specific limitations.



\## 1.2 Objectives



The primary objectives are:



1\. Develop a structured dataset validation pipeline.

2\. Analyse Instagram and X datasets separately.

3\. Perform preprocessing and feature validation.

4\. Compare multiple machine-learning algorithms.

5\. Evaluate model performance using classification and ranking metrics.

6\. Investigate probability calibration methods.

7\. Examine threshold stability and classification errors.

8\. Study feature importance, redundancy, and interactions.

9\. Investigate class-imbalance handling strategies.

10\. Build a reusable prediction pipeline for the final experimental Instagram model.

11\. Document limitations and requirements for future validation.



\## 1.3 Scope



The current prototype covers two platforms:



\- Instagram: experimental model development, evaluation, calibration, and prediction.

\- X: exploratory model development and investigation of dataset-ordering limitations.



The project does not claim that its predictions independently verify the identity or authenticity of a social media account.



\---



\# 2. System Architecture



The system follows a modular machine-learning workflow.



\## 2.1 Architecture Overview



```text

&#x20;               RAW SOCIAL MEDIA DATA

&#x20;                        |

&#x20;            +-----------+-----------+

&#x20;            |                       |

&#x20;         Instagram                   X

&#x20;            |                       |

&#x20;            +-----------+-----------+

&#x20;                        |

&#x20;                 DATA VALIDATION

&#x20;                        |

&#x20;               DATA PREPROCESSING

&#x20;                        |

&#x20;                FEATURE ANALYSIS

&#x20;                        |

&#x20;             MODEL DEVELOPMENT

&#x20;                        |

&#x20;         +--------------+--------------+

&#x20;         |              |              |

&#x20;      Logistic       Random         Decision

&#x20;     Regression      Forest           Tree

&#x20;         |              |              |

&#x20;         +--------------+--------------+

&#x20;                        |

&#x20;                 XGBoost / LightGBM

&#x20;                        |

&#x20;                 MODEL EVALUATION

&#x20;                        |

&#x20;            CALIBRATION AND THRESHOLD

&#x20;                        |

&#x20;              ROBUSTNESS ANALYSIS

&#x20;                        |

&#x20;              FINAL MODEL BUILD

&#x20;                        |

&#x20;              MODEL SERIALIZATION

&#x20;                        |

&#x20;               PREDICTION MODULE

&#x20;                        |

&#x20;               CSV PREDICTION OUTPUT

```



\## 2.2 Main Modules



| Module | Responsibility |

|---|---|

| Data validation | Checks input structure, labels, duplicates and missing values |

| Preprocessing | Handles numerical features and prepares model inputs |

| Training | Trains and compares machine-learning algorithms |

| Evaluation | Measures classification and probability performance |

| Calibration | Evaluates probability calibration methods |

| Error analysis | Investigates false positives, false negatives and persistent errors |

| Robustness | Examines sensitivity to random seeds and sampling choices |

| Prediction | Loads the saved model and generates predictions |

| Reporting | Stores evaluation metrics, metadata and visualizations |



\---



\# 3. Dataset Description



\## 3.1 Dataset Sources



The project uses publicly available dataset files from the following repository:



Macerul, FakeAccountDatasets:  

https://github.com/Macerul/FakeAccountDatasets



The repository identifies dataset prefixes associated with Instagram and Twitter/X. However, the repository information available during this project did not independently establish the original collection methodology, complete label definitions, or redistribution permissions for every file.



Therefore, the datasets are treated as experimental research inputs rather than independently verified ground truth.



\## 3.2 Dataset Inventory



The initial dataset inventory included ten CSV files.



| Dataset | Platform | Records |

|---|---|---:|

| ig\_PD.csv | Instagram | 1,937 |

| ig\_id1.csv | Instagram | 1,194 |

| ig\_id2.csv | Instagram | 785 |

| ig\_id4.csv | Instagram | 576 |

| tw\_id3.csv | X | 2,818 |

| tw\_id7.csv | X | 9,019 |

| tw\_id8.csv | X | 2,503 |

| tw\_id9\_lp.csv | X | 41,499 |

| tw\_id9\_m.csv | X | 50,538 |

| tw\_id\_9\_10.csv | X | 15,810 |

| \*\*Total\*\* | | \*\*126,679\*\* |



The inventory represents record counts, not necessarily unique real-world accounts.



\## 3.3 Selected Experimental Datasets



Two datasets were selected for detailed experiments:



| Property | Instagram | X |

|---|---|---|

| File | ig\_id1.csv | tw\_id9\_lp.csv |

| Original records | 1,194 | 41,499 |

| Duplicate rows removed | 29 | 0 |

| Working records | 1,165 | 41,499 |

| Features used | 9 | 5 in timestamp-free experiment |

| Label column | is\_fake | class |

| Class 0 | 965 | 19,276 |

| Class 1 | 200 | 22,223 |



The numerical class labels are preserved from the source files. Their precise semantic meaning has not been independently verified for every dataset.



\## 3.4 Instagram Features



The final Instagram model uses nine features:



| Feature | Description |

|---|---|

| follower\_following\_ratio | Ratio between follower and following counts |

| user\_biography\_length | Length of the profile biography |

| user\_follower\_count | Number of followers |

| user\_following\_count | Number of followed accounts |

| user\_has\_profil\_pic | Profile picture indicator |

| user\_is\_private | Account privacy indicator |

| user\_media\_count | Number of media items |

| username\_digit\_count | Number of digits in the username |

| username\_length | Username length |



These features represent profile structure and account activity characteristics.



\## 3.5 Data Preprocessing



The Instagram dataset contained 1,194 original records. Exact duplicate rows were removed from the working dataset, resulting in 1,165 records.



The original source file was preserved.



The working class distribution was:



\- Class 0: 965 records.

\- Class 1: 200 records.



The X dataset was evaluated independently. Timestamp-related features were excluded during the timestamp-free experiment after an audit identified extremely strong relationships between timestamp values, row ordering, and class labels.



\---



\# 4. Methodology



\## 4.1 Data Validation



The validation workflow checks:

\- Dataset structure.

\- Required columns.

\- Label availability.

\- Missing values.

\- Duplicate records.

\- Repeated identifiers where identifiers are available.

\- Conflicting labels.

\- Class distribution.



Dataset acceptance remains subject to manual review of provenance, label semantics, and data-use permissions.



\## 4.2 Model Development



Five algorithms were considered:



1\. Logistic Regression.

2\. Decision Tree.

3\. Random Forest.

4\. XGBoost.

5\. LightGBM.



The models were evaluated separately for the selected platform datasets.



Numerical preprocessing included median imputation. Standardization was applied where appropriate, particularly for Logistic Regression.



For the Instagram model, an 80:20 stratified train-test split and five-fold stratified cross-validation were used during baseline development.



Subsequent experiments used repeated stratified cross-validation and nested threshold evaluation.



\## 4.3 Evaluation Metrics



The following metrics were used:



\*\*Accuracy:\*\* Proportion of correctly classified records.



\*\*Precision:\*\* Proportion of positive predictions that are correct according to the dataset labels.



\*\*Recall:\*\* Proportion of positive-labelled records correctly detected.



\*\*F1-score:\*\* Harmonic mean of precision and recall.



\*\*ROC-AUC:\*\* Measures ranking performance across classification thresholds.



\*\*PR-AUC:\*\* Summarizes the precision-recall relationship.



\*\*Brier Score:\*\* Measures the mean squared error of predicted probabilities.



\*\*Log Loss:\*\* Measures the quality of probabilistic predictions.



\*\*Expected Calibration Error (ECE):\*\* Estimates the difference between predicted confidence and observed frequency across probability bins.



Confusion matrices were also used to investigate false positives and false negatives.



\## 4.4 Probability Calibration



The project compared three probability configurations:



\- Uncalibrated XGBoost.

\- XGBoost with sigmoid calibration.

\- XGBoost with isotonic calibration.



Calibration was performed within training partitions to avoid using outer test data for fitting the calibrator.



The evaluation used repeated stratified five-fold outer validation across five random seeds, producing 25 outer-fold evaluations for each calibration method.



\## 4.5 Threshold Selection



A default probability threshold of 0.5 is not necessarily optimal for an imbalanced classification problem.



The project used an inner validation procedure:



1\. Generate out-of-fold probabilities within the training partition.

2\. Find the maximum F1-score.

3\. Retain thresholds within 0.005 of the maximum F1.

4\. Among these candidates, minimize the absolute difference between precision and recall.

5\. Prefer the threshold closest to 0.5.

6\. Use the lower threshold as the final tie-breaker.



The outer test partition was not used to select the threshold.



The threshold stored in the final model is provisional because it was derived from averaged repeated out-of-fold predictions rather than independent external validation.



\## 4.6 Robustness and Sensitivity



Additional experiments investigated:



\- Random-seed sensitivity.

\- Feature ablation.

\- Log-transformed feature engineering.

\- Follower-following balance features.

\- Class-imbalance strategies.

\- Repeated sampling stability.

\- Persistent false-positive and false-negative patterns.

\- Statistical feature discrimination.

\- Feature redundancy and interactions.



These experiments were designed to understand the behaviour of the model rather than to establish production-level generalization.



\---



\# 5. Experimental Results: Instagram



\## 5.1 Baseline Model Comparison



The initial repeated cross-validation experiment compared five algorithms over five folds repeated five times.



| Model | Mean Precision | Mean Recall | Mean F1 | ROC-AUC | PR-AUC |

|---|---:|---:|---:|---:|---:|

| Decision Tree | 0.8530 | 0.8400 | 0.8434 | 0.9044 | 0.7431 |

| LightGBM | 0.8955 | 0.9040 | 0.8974 | 0.9920 | 0.9657 |

| Logistic Regression | 0.7346 | 0.9020 | 0.8069 | 0.9673 | 0.9049 |

| Random Forest | 0.9093 | 0.8890 | 0.8968 | 0.9905 | 0.9630 |

| XGBoost | 0.8945 | 0.9200 | 0.9049 | 0.9925 | 0.9656 |



XGBoost achieved the highest mean F1-score in this experiment, while Random Forest achieved slightly higher mean precision.



\## 5.2 Probability Calibration and Robustness Results



The final calibration robustness experiment evaluated XGBoost across five random seeds and five outer folds per seed.



| Calibration | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |

|---|---:|---:|---:|---:|---:|---:|

| Uncalibrated | 0.9670 | 0.8989 | 0.9140 | 0.9049 | 0.9919 | 0.9645 |

| Sigmoid | 0.9665 | 0.8947 | 0.9160 | 0.9038 | 0.9919 | 0.9645 |

| Isotonic | 0.9636 | 0.9003 | 0.8940 | 0.8912 | 0.9897 | 0.9509 |



Probability quality:



| Calibration | Brier Score | Log Loss | ECE |

|---|---:|---:|---:|

| Uncalibrated | 0.0252 | 0.0927 | 0.0243 |

| Sigmoid | 0.0244 | 0.0881 | 0.0267 |

| Isotonic | 0.0256 | 0.1547 | 0.0211 |



Sigmoid calibration achieved the lowest Brier score and log loss in this experiment. Isotonic calibration achieved the lowest ECE but had weaker F1 and log-loss results.



No calibration method was superior on every metric.



\## 5.3 Feature Engineering



Two feature engineering experiments were compared with the original nine-feature baseline:



\- Log transformations of count features.

\- An additional follower-following balance feature.



Neither experiment produced a consistent improvement in the primary classification metrics and probability quality.



The original nine-feature representation was retained.



\## 5.4 Feature Ablation



Feature ablation was used to investigate the contribution of individual features.



The largest F1 reduction occurred when `user\_media\_count` was removed.



Other noticeable reductions occurred when removing:

\- `username\_length`

\- `user\_has\_profil\_pic`

\- `user\_is\_private`



Removing `follower\_following\_ratio` produced almost no F1 change in the tested ablation, suggesting that some of its information may overlap with the follower and following count features.



These observations are specific to the experimental dataset and validation procedure.



\## 5.5 Class-Imbalance Analysis



Several strategies were tested:

\- Original class distribution with dynamic class weighting.

\- Original unweighted training.

\- Balanced undersampling.

\- Two-to-one undersampling.

\- Two-times oversampling.

\- Four-times oversampling.



A preliminary experiment suggested that two-to-one undersampling could improve F1. However, repeated sampling stability analysis did not support retaining that strategy.



Across ten sampling seeds, undersampling produced lower mean F1, ROC-AUC and PR-AUC than the original unweighted baseline.



Therefore, the original unweighted training approach was retained for the final robustness experiment.



\## 5.6 Persistent Error Analysis



The cross-seed error audit identified a set of records that were repeatedly misclassified by both uncalibrated and sigmoid-calibrated models.



For the uncalibrated model:

\- 1,108 records were always classified correctly.

\- 31 records had intermittent errors.

\- 11 records were persistent false negatives.

\- 15 records were persistent false positives.



The sigmoid model showed:

\- 1,106 always-correct records.

\- 33 intermittent-error records.

\- 11 persistent false negatives.

\- 15 persistent false positives.



The same 26 records were persistently misclassified by both methods.



Feature analysis suggested that low media counts, profile completeness, and follower/following characteristics were associated with some difficult cases.



These associations are descriptive and do not establish causal explanations.



\## 5.7 Feature Redundancy



Variance Inflation Factor (VIF) analysis did not indicate serious linear multicollinearity among the nine Instagram features.



The highest reported VIF was approximately 1.515.



No feature was removed solely on the basis of VIF.



\---



\# 6. Experimental Results: X Platform



\## 6.1 Initial Evaluation



The X dataset initially produced extremely high classification scores, including near-perfect results for several algorithms.



Feature auditing identified two timestamp-related variables with extremely strong relationships to the target labels:



\- `CreatedAt\_encoded`

\- `CollectedAt\_encoded`



The dataset also showed a strong class-ordering pattern, with class 0 records concentrated earlier in the file and class 1 records concentrated later.



These findings raised concerns that models could learn dataset collection or assembly patterns rather than generalizable account characteristics.



\## 6.2 Timestamp-Free Evaluation



After excluding the two timestamp-related features, five features were retained.



| Model | F1 | ROC-AUC | PR-AUC |

|---|---:|---:|---:|

| Logistic Regression | 0.8133 | 0.8933 | 0.8980 |

| Decision Tree | 0.9002 | 0.9489 | 0.9470 |

| Random Forest | 0.9095 | 0.9617 | 0.9650 |

| XGBoost | 0.9098 | 0.9646 | 0.9691 |

| LightGBM | 0.9086 | 0.9639 | 0.9685 |



The results were substantially lower than the initial timestamp-inclusive results.



\## 6.3 Row-Block and Temporal Investigation



The dataset contained one major class transition in its row ordering.



Sequential blocks were dominated by one class or the other. The mixed block also showed sequential changes in class and feature distributions.



A forward-chaining evaluation could not produce valid folds containing both classes in the required training and test partitions.



This was treated as a dataset limitation, not as evidence of successful temporal generalization.



\## 6.4 X Platform Conclusion



The X experiments demonstrate the importance of investigating dataset ordering, timestamp features, and potential source or collection effects.



The current X models are retained only as exploratory research artifacts. They are not presented as independently validated classifiers.



\---



\# 7. Final Model Implementation



\## 7.1 Selected Model



The final experimental Instagram model uses:



| Parameter | Value |

|---|---|

| Algorithm | XGBoost |

| Probability calibration | Sigmoid |

| Input features | 9 |

| Training records | 1,165 |

| Duplicate rows removed | 29 |

| Provisional threshold | 0.438618 |

| Model file | instagram\_final\_model.joblib |



The final model is serialized using Joblib.



A separate metadata file records model and training information.



\## 7.2 Prediction Workflow



The prediction module:



1\. Loads the saved model bundle.

2\. Reads an input CSV file.

3\. Checks that all nine required features are present.

4\. Converts feature values to numeric values.

5\. Handles non-finite and missing values through the preprocessing pipeline.

6\. Generates calibrated probabilities.

7\. Applies the provisional threshold.

8\. Saves the prediction output as a CSV file.



\## 7.3 Prediction Output



The prediction file contains:



\- Original input columns.

\- `estimated\_fake\_score`

\- `predicted\_class`

\- `prediction\_label`

\- `threshold\_used`



The output labels are:

\- Potential fake.

\- Potential genuine.



They represent model-generated classifications based on the supplied dataset labels.



\## 7.4 Pipeline Smoke Test



The prediction pipeline was tested using the original Instagram CSV.



| Item | Result |

|---|---:|

| Input records | 1,194 |

| Predicted potential fake | 202 |

| Predicted potential genuine | 992 |

| Prediction pipeline | Passed |



This was a functional smoke test using training-source data. It is not an independent performance evaluation.



\---



\# 8. Technology Stack



| Technology | Purpose |

|---|---|

| Python 3.12 | Main implementation language |

| Pandas | Data processing |

| NumPy | Numerical operations |

| Scikit-learn | Preprocessing, validation and calibration |

| XGBoost | Final experimental classifier |

| LightGBM | Model comparison |

| Joblib | Model serialization |

| Matplotlib | Visualizations |

| Seaborn | Statistical visualizations |

| PowerShell | Windows environment and execution |



\---



\# 9. Limitations



The following limitations are important when interpreting the results.



\## 9.1 Dataset Provenance



The original collection methodology, complete label definitions, and licensing conditions have not been independently verified for all selected datasets.



\## 9.2 Label Semantics



The source labels are preserved, but their exact meanings cannot be assumed to be identical across datasets or platforms.



\## 9.3 Account Identifiers



The selected Instagram dataset does not provide verified stable account identifiers suitable for account-level group splitting. Therefore, account-level leakage checks could not be established.



\## 9.4 Independent Validation



No independent external dataset was used to validate the final Instagram model.



\## 9.5 Repeated Cross-Validation



Repeated cross-validation provides useful information about sensitivity to data partitions, but overlapping folds do not represent independent external test datasets.



\## 9.6 X Dataset Ordering



The X dataset's class ordering and timestamp patterns prevent strong claims about future or independent generalization.



\## 9.7 Platform Changes



Social media profile characteristics and platform behaviour can change over time. Model performance may not remain stable on newly collected data.



\## 9.8 Ethical Considerations



A model score is not proof that an account is fake. Incorrect classification could affect genuine users. Predictions should not be used as the sole basis for account suspension, reporting, or other enforcement decisions.



\---



\# 10. Future Scope



The following improvements are recommended:



1\. Obtain datasets with verified source provenance and documented label definitions.

2\. Obtain stable account identifiers for group-based validation.

3\. Conduct independent external testing.

4\. Evaluate performance on newly collected data.

5\. Investigate temporal generalization using correctly ordered datasets.

6\. Extend the framework to additional platforms when suitable datasets are available.

7\. Develop a research demonstration interface.

8\. Introduce human-review workflows for uncertain predictions.

9\. Monitor calibration and feature distribution changes over time.

10\. Review dataset licensing and platform terms before redistribution or deployment.



\---



\# 11. Conclusion



Fake Social Intelligence v3 demonstrates a modular machine-learning research workflow for studying potentially fake social media accounts.



The Instagram experiments covered multiple algorithms, repeated cross-validation, probability calibration, threshold selection, robustness analysis, class-imbalance sensitivity, feature ablation, and persistent error investigation.



An experimental XGBoost model with sigmoid probability calibration was saved and integrated into a working CSV prediction pipeline.



The X experiments also demonstrated why unusually high model scores must be investigated for possible dataset-ordering and timestamp-related effects.



The project therefore delivers more than a trained classifier: it includes an evaluation workflow and explicit documentation of methodological limitations.



The current system should be considered a completed experimental research prototype. Independent validation, verified dataset provenance, and stronger account-level evaluation are still required before any production deployment or real-world enforcement use.



\---



\# 12. References



1\. Macerul. \*FakeAccountDatasets\*. GitHub repository.  

&#x20;  https://github.com/Macerul/FakeAccountDatasets  

&#x20;  Accessed: 28 December 2026.



2\. Chen, T., and Guestrin, C. (2016). \*XGBoost: A Scalable Tree Boosting System\*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.



3\. Pedregosa, F., et al. (2011). \*Scikit-learn: Machine Learning in Python\*. Journal of Machine Learning Research, 12, 2825–2830.



4\. Niculescu-Mizil, A., and Caruana, R. (2005). \*Predicting Good Probabilities with Supervised Learning\*. Proceedings of the 22nd International Conference on Machine Learning.



\*\*Reference note:\*\* The dataset repository is the identified project input source. Original dataset papers, collection documentation, and licensing details should be added when independently verified. The algorithm references above describe methods used in the project; they do not establish the provenance of the datasets.



\---



\*\*End of Report\*\*

