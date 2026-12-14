# House-Price-Predictor
Predcits the price of houses/properties based on property configurations and location coordinates.
PROJECT REPORT: House Price Prediction Using Machine Learning
1. Define a Problem
The real estate market is highly dynamic, and property prices fluctuate based on numerous factors such as location, property size, amenities, and market trends. The core problem is to build a predictive machine learning model that can accurately estimate the price of a house based on its structural and locational attributes. This helps eliminate the guesswork involved in property valuation, providing a data-driven approach to real estate pricing.
2. Understanding the Business Problem
In the Indian real estate market, buyers, sellers, and investors often struggle to determine the fair market value of a property. Overpricing can lead to stagnant listings, while underpricing results in financial loss. Furthermore, factors like RERA registration, readiness to move, and specific city locales heavily influence buyer decisions.
The business objective of this project is to develop an intelligent, automated valuation tool that analyzes historical property data to predict prices in "Lakhs". This solution will empower stakeholders to make informed, financially sound decisions and can be integrated into real estate portals to provide instant quotes to users.
3. Get the Data
The dataset used for this project (House_Price.csv) comprises 29,451 property listings across various cities in India.
The dataset includes the following key variables:
Target Variable: TARGET(PRICE_IN_LACS) (Price of the property in Lakhs).
Property Details: BHK_NO., BHK_OR_RK, SQUARE_FT (Area).
Status & Legal: UNDER_CONSTRUCTION, READY_TO_MOVE, RERA (Registered or not), RESALE.
Location: ADDRESS, LONGITUDE, LATITUDE.
Seller Info: POSTED_BY (Owner, Dealer, Builder).
4. Explore and Pre-process Data
Before feeding the data into machine learning algorithms, extensive preprocessing was performed:
Missing Values & Duplicates: The dataset was checked for null values and duplicate rows. Duplicates were removed to prevent data leakage.
Outlier Treatment: Features like SQUARE_FT and TARGET(PRICE_IN_LACS) contained extreme outliers. Capping techniques (using IQR bounds) were applied to restrict extreme values and stabilize the model.
Target Transformation: The target variable (Price) was highly right-skewed. A Log Transformation was applied to make the distribution more normal, which significantly improves the performance of regression models.
Class Imbalance Handling: Categorical variables like RESALE and RERA showed class imbalance, which was noted and handled appropriately during the modeling phase.
5. Choosing the Python Platform
The project was developed using the Python programming language due to its robust ecosystem for data science and machine learning. The following libraries and tools were utilized:
Pandas & NumPy: For data manipulation and numerical computations.
Scikit-Learn: For building, training, and evaluating machine learning models.
Matplotlib & Seaborn: For Exploratory Data Analysis (EDA) and visualizations.
Joblib: For saving the trained model and scaler for deployment.
Streamlit: For building the interactive web-based user interface.
Jupyter Notebook: For iterative development and experimentation.
6. Create Features
Feature engineering was crucial to extract maximum value from the raw data:
Location Parsing: The ADDRESS column was parsed to extract specific cities and localities, which were then converted into categorical features.
One-Hot Encoding: Categorical variables (like City, Posted_By, BHK_OR_RK) were encoded into numerical formats using One-Hot Encoding so that regression algorithms could process them.
Feature Scaling: Numerical features such as SQUARE_FT, LONGITUDE, and LATITUDE were standardized using StandardScaler to ensure that no single feature dominated the model's learning process due to its scale.
7. EDA (Exploratory Data Analysis)
Extensive EDA was conducted to understand underlying patterns:
Price Distribution: Visualized the skewness of property prices and the effect of log transformation.
Correlation Analysis: Found a strong positive correlation between SQUARE_FT and TARGET(PRICE_IN_LACS).
Categorical Insights: Analyzed how RERA-approved properties and Ready-to-Move flats command different price premiums compared to under-construction properties.
Geospatial Analysis: Mapped longitude and latitude to understand city-wise price clustering (e.g., Mumbai and Bangalore showing higher price concentrations).
8. Create Model
Multiple regression algorithms were trained and compared to find the best fit:
Linear Regression
Decision Tree Regressor
Support Vector Regressor (SVR)
K-Nearest Neighbors (KNN)
Gradient Boosting & AdaBoost Ensembles
Random Forest Regressor
The Random Forest Regressor emerged as the most robust model. Hyperparameter tuning was performed, finalizing the model with 150 estimators (trees) and a max depth of 15 to balance bias and variance.
9. Model Evaluation
The models were evaluated using standard regression metrics on the unseen Test Set (20% split):
Metric
Random Forest (Best Model)
Train R²
0.8795
Test R²
0.8328
Train RMSE
27.37 Lacs
Test RMSE
36.39 Lacs
Overfitting Check
Minimal (Acceptable Gap)
Conclusion on Evaluation: The Random Forest model achieved a Test R² of 0.832, meaning it successfully explains ~83.2% of the variance in property prices. The RMSE of ~36.39 Lacs is considered highly acceptable given the massive variance in Indian real estate prices (ranging from 10 Lacs to several Crores).
