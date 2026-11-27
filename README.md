# RecruitRestaurantVisitor_DemandForecasting_LightGBM_Alper
On "Recruit Restaurant Visitor Forecasting" dataset, restaurant demand forecasting via LightGBM

The Problem: In retail and hospitality supply chains, accurate demand forecasting is highly volatile and complex due to shifting consumer behaviors, weekly cyclicality, and localized trends. Restaurant operators face a continuous financial trade-off: under-predicting traffic causes immediate stockouts and lost revenue, while over-predicting results in inventory spoilage and bloated labor costs. The primary analytical challenge is that raw historical visitor volumes contain heavy noise and localized variance. Standard time-series models fail to capture short-term operational momentum, historical bi-weekly cycles, and the specific traffic volatility unique to different restaurant genres across major metropolitan areas like Tokyo and Osaka.

The Solution: To resolve this high-dimensional regression task, we engineered an end-to-end Machine Learning pipeline utilizing a Gradient-based One-Side Sampling LightGBM (LGBM-GOSS) regressor. The architecture transforms temporal data into highly structured tabular signals through advanced multi-scale feature extraction.The optimized solution include:

Multi-Scale Temporal & Memory Matrix: Engineered short-term momentum trackers (lag_visitors_1d), weekly cycles (lag_visitors_7d), and bi-weekly baselines (lag_visitors_14d) to map complex consumer habits.
Rolling Statistical Windows: Extracted rolling means and rolling standard deviations (rolling_mean_7d, rolling_std_7d) to provide the model with dynamic updates on recent traffic direction and volatility.
Logarithmic Scaling: Applied a natural log transform to the target visitor matrix to control target skewness and penalize variance during tree-based split optimizations.
Leakage-Free Production Pipeline: Chained structural ColumnTransformer modules with OrdinalEncoder and SimpleImputer mechanisms to guarantee deterministic data preprocessing ready for real-time API environments.

Key Technical Challenges:

Severe Compute and Training Bottlenecks: Initially, evaluating large parameter combinations on extensive relational datasets utilizing traditional search routines caused severe notebook time-outs and high CPU latencies.
Mitigation: Re-engineered the training framework by setting the model to look at native categorical structures, switching the boosting mechanism to GOSS (Gradient-based One-Side Sampling), and forcing full CPU-thread parallelization (n_jobs=-1). This micro-optimization slashed processing runtime from 17 minutes down to under 90 seconds on the actual Kaggle live dataset.
Temporal Data Leakage Risks: Standard cross-validation splits datasets randomly, inadvertently allowing future data to leak into past predictions.
Mitigation: Enforced a strict chronological Time-Based Split strategy, completely isolating the final 60 days of data into an untouchable test partition to simulate a real-world production deployment.
High Outlier Volatility (RMSE vs. MAE): Initial iterations suffered from large error spikes during unmapped high-variance events, skewing the model's global prediction boundaries.
Mitigation: Injected the 7-day rolling standard deviation feature. By explicitly feeding the historical variance back into the LightGBM trees, the model learned to adjust its boundaries dynamically during volatile periods, shrinking the RMSE-MAE gap.

Results: 

Radical Explanatory Power Squeeze: By shifting from a baseline feature set to advanced rolling window metrics, the model’s Coefficient of Determination (R^2 Score) leaped from 0.36 to 0.47, capturing nearly half of the entire system's variance.
High Operational Precision: The Mean Absolute Error (MAE) dropped to 7.88, meaning the model predicts daily restaurant traffic within an average margin of fewer than 8 customers—providing highly actionable precision for ingredient purchasing and staffing schedules.
Mitigation of Outlier Errors: The Root Mean Squared Error (RMSE) dropped significantly to 13.17, mathematically proving that the model successfully minimized catastrophic prediction errors during volatile operational days.
Strategic Shifting in Feature Priorities: Post-optimization feature importance diagnostics confirmed a highly logical shift: the model moved away from relying heavily on static locations and placed its highest predictive weight directly on day_of_week and rolling_mean_7d, proving that the pipeline is capturing true temporal consumer habits.

Project Architecture:

Imports, Data Loading and Merging
EDA and Feature Engineering (Date & Lag Features)
Time-Based Split and Target Log Transformation
Scikit-Learn Pipeline and CPU-Friendly Hyperparameter Tuning
Test Metrics and Feature Importance Analysis
Residual Diagnostics and Structural Interpretations
Prediction Interface: Actual vs. Predicted Validation

Demo Addition: Streamline and Gradio demo addition in file: lightgbm-recruitrestaurantvisitorforecasting-alper_demo.ipynb

To make the forecasting pipeline accessible for interactive exploration and stakeholder evaluation, this project includes lightweight Streamlit (streamlit_demo.py) and Gradio (gradio_demo.py) web interfaces built directly on top of the serialized best_model pipeline (demand_model.joblib). The Streamlit dashboard allows users to select a specific restaurant (air_store_id) and target date to compare predicted versus actual visitor counts, inspect the underlying engineered features, and visualize the trailing 30-day visitor trend, while the Gradio interface provides a streamlined form for rapid single-record demand inference. Both demos can be launched locally after running the notebook's artifact export cell via streamlit run streamlit_demo.py and python gradio_demo.py.
