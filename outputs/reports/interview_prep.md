# CLV Project — Interview Preparation Guide

120 questions across 6 categories, answers grounded in decisions actually made in this project.

---

## 1. General ML/Data Science Interview Questions (20)

1. **Walk me through this project end-to-end.**
   Raw transactions -> cleaned (cancellations/errors removed) -> customer-level RFM+behavioral feature table -> strict time-based historical/target windows define the label (future 90-day revenue) -> out-of-time train/test split -> 6 models compared via CV -> 2 tuned via RandomizedSearchCV+GridSearchCV -> evaluated on an untouched out-of-time test set -> explained with SHAP -> segmented into 4 business tiers -> served via Streamlit and a `predict.py` production script.

2. **What was the hardest part of this project?**
   Defining the target variable without leakage - keeping the historical feature window and future target window from overlapping, and using the cutoff date (not "today") for time-relative features.

3. **How do you avoid overfitting on a small dataset (512 customers)?**
   Shallow trees, row/column subsampling, 5-fold CV during selection/tuning, and an out-of-time test set untouched until final evaluation, plus a learning-curve check.

4. **Why regression over classification for CLV?**
   The business question is "how much revenue" - continuous - and segmentation is derived from the continuous prediction, giving flexibility to redefine tiers without retraining.

5. **What would you do differently with more time?**
   Multi-cutoff sliding-window targets, a BG/NBD + Gamma-Gamma probabilistic baseline, Bayesian hyperparameter search.

6. **How do you explain a negative R2 to a non-technical stakeholder?**
   "The model currently predicts about as well as guessing the average for everyone - here's why, and here's what I'd check next," then walk through the diagnostic plots rather than hiding the number.

7. **Difference between validation and test sets in your pipeline?**
   Validation = K-Fold CV strictly within train (model comparison + tuning). Test = separate out-of-time window touched exactly once at final evaluation.

8. **How would you productionize this for real-time scoring?**
   Wrap `predict.py`'s scoring logic in a FastAPI endpoint, load artifacts once at startup, never re-fit per request.

9. **What monitoring would you put in production?**
   Feature drift, prediction drift, periodic re-evaluation against realized revenue once the target window closes.

10. **When do you retrain the model?**
    On a schedule aligned with the target window cadence, or trigger-based on detected drift.

11. **Your approach to reproducibility?**
    Fixed random_state=42 everywhere, all artifacts saved via joblib with a documented manifest, pure functions throughout.

12. **How do you handle a new customer with no purchase history?**
    Cold-start problem - no features exist yet; needs a separate approach (channel/demographic-based) until history accumulates.

13. **Why Python for this?**
    Full pipeline in one ecosystem - pandas, scikit-learn/XGBoost/LightGBM, SHAP, Streamlit - avoids cross-language handoffs.

14. **Testing strategy for this codebase?**
    Every `src/` module is pure, independently callable functions - ideal for unit tests (e.g., "cancelled invoices removed," "no historical/target overlap").

15. **How do you communicate model limitations to leadership?**
    Lead with what the model IS good for (relative ranking) before what it isn't (precise guarantees), always pair a metric with its caveat.

16. **Business cost of a false negative (missed future VIP)?**
    Under-investment in a customer about to become valuable - lost upsell/retention opportunity.

17. **Business cost of a false positive (predicted VIP incorrectly)?**
    Wasted marketing/retention spend - less severe than a false negative here, but real.

18. **How does this project show independent engineering judgment?**
    Explicit reasoning for every decision (window lengths, IQR k, log-transform) rather than defaulting to textbook choices.

19. **What would you ask a stakeholder before starting this for real?**
    What decisions the score drives, acceptable latency, cost of being wrong in each direction.

20. **How is this different from a Kaggle notebook?**
    Modular src/ code, leakage-safe time-based splitting, saved/documented production inference, a stakeholder dashboard, explicit business framing throughout.

---

## 2. Machine Learning Questions (20)

1. **Why tree-based models over deep learning?**
   512 rows of tabular data - deep learning needs far more data to beat gradient boosting/forests on tabular problems.

2. **Explain gradient boosting in one sentence.**
   Each new tree predicts the residual errors of the ensemble so far, incrementally correcting mistakes.

3. **Why did Linear Regression perform competitively here?**
   The synthetic demo data has near-random, largely linear/noisy structure by construction - real data with genuine non-linear interactions should favor boosting/forests.

4. **Bias-variance tradeoff, and where you see it here?**
   The flat, converged learning curve shows a high-bias regime - low variance but not enough signal to fit; more data wouldn't help much without genuinely predictive features.

5. **Why log-transform the target?**
   Revenue is right-skewed (skew ~1.55); training on log1p(revenue) prevents large orders from dominating the loss, expm1 inverts at prediction time.

6. **RandomizedSearchCV vs GridSearchCV?**
   Grid exhaustively tries every combination; Randomized samples a fixed number from distributions - cheaper for wide spaces, used first before a narrow confirmatory grid search.

7. **XGBoost vs vanilla Gradient Boosting?**
   XGBoost adds L1/L2 regularization, efficient split-finding, built-in missing-value handling, parallelized construction.

8. **Why tune subsample/colsample_bytree?**
   Row/column subsampling regularizes against overfitting, especially important on 512 rows.

9. **Why TreeExplainer over KernelExplainer?**
   Exact and efficient for tree models by exploiting tree structure; KernelExplainer is model-agnostic but slower/approximate.

10. **Feature importance vs SHAP values?**
    Importance gives one global number with no direction; SHAP gives per-prediction, per-feature contribution, both global and local, correctly handling interactions.

11. **How did you detect multicollinearity?**
    Correlation heatmap; found TotalTransactions/Frequency and CustomerAge/DaysSinceFirstPurchase identical, dropped duplicates in preprocessing.

12. **Why median imputation over mean?**
    Skewed distributions confirmed by EDA; median is robust to skew/outliers.

13. **What does handle_unknown="ignore" do?**
    Prevents a crash on an unseen category (e.g., new country) at prediction time - zeros out those columns instead of erroring.

14. **How do you choose K in K-Fold CV?**
    5 or 10 standard; 5 chosen here given the small dataset to keep folds meaningfully sized.

15. **What's an out-of-time split, and why not train_test_split?**
    Two chronologically ordered windows where test's target period starts after train's ends - required because random splitting leaks future info into training for a temporally-defined target.

16. **Why did tuning converge on shallow trees?**
    Data-driven outcome given only 512 rows - deep trees would memorize noise; this is the search correctly fighting complexity.

17. **Role of min_child_weight in XGBoost?**
    Minimum sum of instance weights per leaf - prevents overly specific, low-support splits.

18. **How would you handle class imbalance for a churn classification variant?**
    Class weighting, stratified CV, precision/recall/F1/PR-AUC instead of accuracy.

19. **Strategy if XGBoost, LightGBM, RandomForest perform similarly?**
    Prefer simplest/fastest to maintain; consider ensembling only if it demonstrably improves out-of-time metrics.

20. **How would you validate SHAP explanations are trustworthy?**
    Check SHAP signs match domain intuition and dependence plots show smooth, mostly-monotonic patterns rather than noisy scatter.

---

## 3. Business Understanding Questions (20)

1. **What is CLV?**
   Total revenue/profit a business expects from a customer over the relationship - here, predicted revenue over the next 90 days.

2. **Why care about CLV instead of total revenue?**
   Total revenue is backward-looking; CLV is forward-looking and customer-specific, enabling proactive investment decisions.

3. **How does CLV inform CAC decisions?**
   A channel is worth the spend only if CLV of acquired customers exceeds CAC by a healthy margin (rule of thumb CLV:CAC >= 3:1).

4. **Historical vs predictive CLV?**
   Historical sums past revenue; predictive forecasts future revenue with a model - this project is predictive.

5. **Why segment customers instead of treating everyone the same?**
   Different segments warrant different investment; equal spend on VIP and one-time buyer is inefficient.

6. **Pareto principle's relevance to CLV?**
   A small % of customers often drive disproportionate revenue; segmentation is designed to surface that concentration.

7. **How would marketing use VIP vs Low Value differently?**
   VIP: dedicated account management, early access. Low Value: low-cost automated campaigns only.

8. **KPIs to track model business value?**
   CLV:CAC trend, retention-campaign ROI vs blanket campaigns, revenue concentration in top predicted tiers over time.

9. **Why a 90-day prediction window?**
   Balances enough future signal to be actionable against staying close enough to "now" for near-term campaign planning - a tunable business tradeoff.

10. **How would you pitch this to a non-technical CMO?**
    "This tells you, before it happens, which customers are about to become most valuable, so you invest budget where it pays off."

11. **Real-world example of CLV done well?**
    Starbucks Rewards uses frequency/spend to trigger personalized offers lifting customers near a value threshold.

12. **How does CLV relate to churn prediction?**
    Churn predicts whether a customer leaves; CLV predicts how much they're worth if they stay - combined, more actionable than either alone.

13. **Risk of over-relying on a CLV model?**
    Model uncertainty could misallocate real budget if treated as ground truth rather than one input among several.

14. **How would you explain one customer's CLV to a sales rep?**
    SHAP waterfall plot - show which specific behaviors pushed their prediction up or down from the average.

15. **Quantile vs fixed-value segment thresholds?**
    Quantile self-adjusts as the business grows; fixed value is more interpretable but needs manual retuning as revenue scales.

16. **How would a subscription business's CLV differ?**
    Often (ARPU x expected tenure)/churn rate rather than transaction-level RFM aggregation, since revenue is recurring.

17. **Danger of using CLV to justify discounting?**
    Discounting a genuinely low-CLV customer to retain them may cost more than the retained revenue is worth.

18. **How often should segments be recomputed?**
    Aligned with the target window cadence (~90 days or rolling monthly) - stale segments mistarget campaigns.

19. **Relationship between product diversity and CLV here?**
    Higher diversity suggests broader engagement/less dependency on one product - hypothesized stickier/higher-CLV, though not confirmed by the low-signal demo data.

20. **How would you measure ROI of the CLV system itself?**
    A/B test: campaign performance for CLV-targeted vs. non-CLV-targeted control group, not just offline model metrics.

---

## 4. Feature Engineering Questions (20)

1. **Why RFM as the foundation?**
   Recency, Frequency, Monetary are jointly the strongest, cheapest-to-compute predictors of future purchase behavior.

2. **Why StdSpending in addition to Monetary?**
   Two customers with identical total spend can have very different volatility - meaningful and invisible to a single total.

3. **Why median-impute AvgPurchaseInterval for single-order customers?**
   Zero would falsely claim constant buying; population median is a defensible default.

4. **Why normalize ProductDiversity by order count?**
   Isolates genuine diversity from customers who simply order more often.

5. **Why mode (not most recent) country per customer?**
   Some customers order from multiple countries; mode is more representative of typical behavior.

6. **Why is WeekendPurchaseRatio useful?**
   Proxies for customer type (business vs personal buyer) - segments respond differently to promotional timing.

7. **Why drop TotalTransactions and DaysSinceFirstPurchase in preprocessing?**
   Identical to Frequency and CustomerAge respectively - duplicate signal wastes dimensionality and muddies feature importance.

8. **How would you engineer a discount-usage feature?**
   % of orders with a discount code, or average discount depth per customer - signals price sensitivity.

9. **How would you engineer return ratio safely (no leakage)?**
   From a separate, unaltered copy of historical-window cancellation rows, taken before the main pipeline strips cancellations for revenue purposes.

10. **Why build features only on the historical window?**
    Any feature using post-cutoff data leaks information unavailable at real prediction time - the most common leakage vector.

11. **How do you handle a customer who churns mid-history?**
    Recency/DaysSinceLastPurchase naturally reflect the gap - no special handling needed.

12. **Risk of using full-history TotalRevenue as a feature?**
    None inherently (it's historical), but worth checking via SHAP it doesn't overshadow more nuanced features.

13. **How would you add recency-weighted monetary value?**
    Weight each transaction's contribution to Monetary by a decay function of its age.

14. **Why compute AvgBasketSize?**
    Line items per order signals purchase complexity/intent, different from order frequency alone.

15. **What would you check before adding a new feature?**
    Computable strictly within the historical window, not redundant with existing features, clear business interpretation.

16. **How would you detect a leaky feature after the fact?**
    Suspiciously high performance plus one feature dominating SHAP importance.

17. **Why not use raw StockCode directly?**
    Too high cardinality for a customer-level table with hundreds of rows - UniqueProducts/ProductDiversity are the aggregated version.

18. **How would you handle seasonality?**
    Features like "purchases in Nov/Dec vs rest of year" or month-of-first-purchase.

19. **Why collapse rare countries into "Other"?**
    Avoids a sparse explosion of near-empty one-hot columns that mostly encode noise.

20. **How would you validate a new feature actually helps?**
    Add it, rerun the same CV comparison and out-of-time evaluation, check for real improvement.

---

## 5. Model Evaluation Questions (20)

1. **Why report MAE, RMSE, R2, and MAPE together?**
   Each captures a different failure mode - no single metric tells the whole story.

2. **Why is R2 negative, and is that a bug?**
   Not a bug - reflects limited signal in the synthetic demo data, confirmed by the flat prediction-vs-actual scatter and converged learning curve.

3. **Why add an epsilon to the MAPE denominator?**
   MAPE divides by actual value, unstable near zero; epsilon avoids blow-up, disclosed as a known limitation.

4. **What does a residual plot show that a metric doesn't?**
   Whether errors are randomly scattered or systematically patterned (e.g., under-predicting high spenders).

5. **What does a flat horizontal band in prediction-vs-actual mean?**
   The model predicts close to a constant regardless of outcome - visual signature of near-zero learned signal.

6. **Interpreting a flat, close learning curve?**
   High-bias regime - not overfitting, but a real ceiling on how much signal exists, not fixable with more of the same data.

7. **What would a good learning curve look like on real data?**
   Training error starting below validation, both converging downward as data grows.

8. **Why out-of-time test instead of random holdout?**
   Random holdout lets future info leak via customer overlap across time periods.

9. **How to choose between two close-performing tuned models?**
   Lower CV variance, faster retraining time, easier interpretability - not just the single best point estimate.

10. **Danger of tuning on the test set?**
    Stops being an unbiased generalization estimate - effectively becomes training data.

11. **How would you build confidence intervals around predictions?**
    Quantile regression (P10/P50/P90) or bootstrap resampling across multiple trained models.

12. **Why 5-fold CV instead of a single split for model comparison?**
    A single split is noisy; 5-fold averages over 5 splits, giving mean and std for a more reliable ranking.

13. **What if test MAE is much worse than CV MAE?**
    Investigate genuine distribution shift between periods rather than assuming pure noise.

14. **How do you evaluate segmentation quality separately from regression metrics?**
    Check whether predicted-CLV segments show real separation in actual realized future revenue.

15. **Tradeoff of longer vs shorter target windows on evaluation?**
    Longer = harder to predict precisely but more representative of lifetime value; shorter = easier to validate quickly.

16. **How would you detect leakage if performance looked suspiciously good?**
    One feature dominating importance, verify window boundaries programmatically, re-run with that feature removed.

17. **Role of CV standard deviation in model selection?**
    A model with lower mean but higher variance may be less reliable than one with slightly higher mean but tighter variance.

18. **How would you present results to a skeptical engineering lead?**
    Explicit out-of-time methodology, full metric suite (not cherry-picked), diagnostic plots, honest negative-R2 explanation with a path to validate on real data.

19. **Why clip negative predictions to zero?**
    Revenue can't be negative; without clipping, expm1 inversion could produce nonsensical negative figures.

20. **What changes for a churn classification variant?**
    Swap MAE/RMSE/R2 for precision/recall/F1/PR-AUC, residual plots for a confusion matrix.

---

## 6. Deployment Questions (20)

1. **Why Streamlit over Flask/FastAPI for the dashboard?**
   Purpose-built for interactive data-science dashboards with minimal frontend code.

2. **How would you add a real-time scoring API?**
   Wrap predict.py's scoring logic in FastAPI, load artifacts once at startup, expose a /predict endpoint.

3. **Why does the Dockerfile install libgomp1?**
   XGBoost/LightGBM depend on OpenMP; without it the container crashes on import.

4. **Why bind to 0.0.0.0 instead of localhost in the container?**
   localhost only accepts connections from inside the container; 0.0.0.0 listens on all interfaces.

5. **Streamlit Cloud vs self-hosted Docker tradeoff?**
   Cloud: fastest, free, but limited control and cold-start sleep. Docker: full control and portability, but you manage hosting/scaling.

6. **How would you version the model in production?**
   Tag each artifact bundle with a training run ID/date, store multiple versions, support rollback.

7. **How would you handle a raw-data schema change?**
   Pipeline fails loudly at load/standardize_dtypes rather than silently producing wrong features.

8. **What would you monitor post-deployment?**
   Uptime/response time, Docker HEALTHCHECK status, periodic re-evaluation against realized revenue.

9. **How would you scale from 512 to 5 million customers?**
   Distributed feature engineering (Spark/Dask), offline batch scoring, precomputed predictions in a database.

10. **Why cache data/model loading in Streamlit?**
    Streamlit reruns the whole script on every interaction; caching avoids reloading multi-MB artifacts every click.

11. **How would you secure a dashboard with sensitive data?**
    Authentication (SSO or reverse-proxy auth), avoid exposing raw CustomerID-to-PII mappings unnecessarily.

12. **CI/CD story for this project?**
    On push to main: run tests, rebuild Docker image, redeploy via CI triggering the hosting platform's auto-deploy.

13. **How would you roll back a bad model deployment?**
    Keep the previous final_model.joblib (and matching pipeline) available, switch the loaded path back.

14. **Cost implication of frequent vs rare retraining?**
    Frequent: current but costly and needs stability monitoring. Rare: risks drift. Cadence should be drift-informed.

15. **How would you deploy behind a company's internal infrastructure?**
    Docker image to a private registry, deployed via existing orchestration (ECS/Kubernetes), reachable via internal DNS/VPN.

16. **What happens if the model file is missing/corrupted at startup?**
    Currently raises an exception; production should add an explicit startup health check that fails fast with a clear error.

17. **How would you handle secrets for a live database connection?**
    Environment variables injected at deploy time via the platform's secrets manager, never hardcoded.

18. **What's the latency profile, and where are bottlenecks?**
    Model/CSV loading is the main one-time cost (mitigated by caching); per-interaction latency is fast on 512 rows - would need reconsideration at much larger scale.

19. **Why keep predict.py separate from the Streamlit app?**
    Decouples inference from UI - callable from a cron job, CI pipeline, or future API without duplicating logic.

20. **How would you A/B test a new model version in production?**
    Route a fraction of scoring requests to the new model, compare downstream campaign outcomes before full cutover.

