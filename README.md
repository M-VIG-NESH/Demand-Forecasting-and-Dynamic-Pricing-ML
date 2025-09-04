# Demand Forecasting and Dynamic Pricing

A comprehensive machine learning application for demand forecasting and dynamic pricing optimization using Amazon product dataset. This project combines advanced ML algorithms with a user-friendly web interface to help businesses make data-driven pricing decisions.

## 🚀 Features

- **Demand Forecasting**: Predict product demand using multiple ML algorithms (XGBoost, LightGBM, CatBoost)
- **Dynamic Pricing**: Generate optimal pricing strategies based on market conditions
- **Interactive Web Interface**: Flask-based dashboard with real-time predictions
- **Comprehensive Analytics**: Visualizations and statistical analysis
- **API Endpoints**: RESTful APIs for integration with other systems

## 📊 Dataset

This project uses an enhanced Amazon product dataset containing:
- **1,050 products** across multiple categories
- **38 features** including pricing, ratings, marketing metrics, and seasonal data
- **Categories**: Electronics, Home & Garden, Sports & Outdoors, Health & Beauty, Books & Media
- **Time-based features**: Seasonality, holidays, weekends
- **Competitive intelligence**: Competitor pricing and market share data

## 🛠️ Technology Stack

- **Backend**: Flask, Python
- **Machine Learning**: Scikit-learn, XGBoost, LightGBM, CatBoost
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Frontend**: HTML, CSS, Bootstrap
- **Model Persistence**: Joblib

## 📈 Model Performance

The project implements a stacked ensemble model combining multiple algorithms:

<div align="center">
  <img src="images/actual_vs_predicted.png" alt="Actual vs Predicted" width="500"/>
</div>

**Key Metrics:**
- **R² Score**: 0.85+
- **MAE**: Optimized for business requirements
- **Cross-validation**: 5-fold validation for robust performance

## 🔍 Data Analysis

### Correlation Analysis
<div align="center">
  <img src="images/correlation_heatmap.png" alt="Correlation Heatmap" width="500"/>
</div>

### Model Residuals
<div align="center">
  <img src="images/residuals.png" alt="Model Residuals" width="500"/>
</div>

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/demand-forecasting-dynamic-pricing.git
   cd demand-forecasting-dynamic-pricing
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python app.py
   ```

4. **Access the web interface**
   - Open your browser and navigate to `http://localhost:5000`
   - Use the dashboard for predictions and pricing recommendations

## 📁 Project Structure

```
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── Data/                 # Dataset files
│   ├── amazon.csv        # Original dataset
│   └── amazon_cleaned.csv # Processed dataset
├── Models/               # Trained ML models
│   ├── best_model.pkl    # Best performing model
│   ├── preprocessor.pkl  # Data preprocessing pipeline
│   ├── feature_info.pkl  # Feature information
│   └── results_summary.pkl # Model results
├── Notebooks/            # Jupyter notebooks
│   ├── EDA.ipynb        # Exploratory Data Analysis
│   └── ModelTraining.ipynb # Model training and evaluation
├── templates/            # HTML templates
│   ├── index.html       # Main dashboard
│   ├── predict.html     # Prediction interface
│   └── pricing.html     # Dynamic pricing interface
└── images/              # Visualization outputs
    ├── actual_vs_predicted.png
    ├── correlation_heatmap.png
    └── residuals.png
```

## 🔧 API Endpoints

### Demand Prediction
```http
POST /api/predict
Content-Type: application/json

{
  "price": 99.99,
  "rating": 4.5,
  "marketing_budget": 500,
  "stock_level": 100,
  "competitor_price": 95.99,
  "category": "Electronics"
}
```

### Dynamic Pricing Recommendations
```http
POST /api/pricing_recommendations
Content-Type: application/json

{
  "price": 99.99,
  "rating": 4.5,
  "marketing_budget": 500,
  "stock_level": 100,
  "competitor_price": 95.99
}
```

### Summary Statistics
```http
GET /api/summary_stats
```

## 🎯 Key Features Explained

### 1. Demand Forecasting
- **Multi-algorithm approach**: Combines XGBoost, LightGBM, and CatBoost
- **Feature engineering**: Creates derived features like price elasticity and marketing efficiency
- **Seasonal modeling**: Accounts for time-based patterns and trends

### 2. Dynamic Pricing
- **Competitive analysis**: Considers competitor pricing and market position
- **Revenue optimization**: Balances price and demand for maximum revenue
- **Strategy recommendations**: Provides multiple pricing scenarios

### 3. Web Interface
- **Real-time predictions**: Instant demand forecasting
- **Interactive dashboards**: Visual analytics and insights
- **Responsive design**: Works on desktop and mobile devices

## 📊 Business Impact

This application helps businesses:
- **Optimize pricing strategies** based on market conditions
- **Predict demand fluctuations** for better inventory management
- **Maximize revenue** through data-driven pricing decisions
- **Understand market dynamics** through comprehensive analytics

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

- [@Vignesh](https://github.com/M-VIG-NESH)

## 🙏 Acknowledgments

- Amazon for providing the dataset inspiration
- The open-source community for the amazing ML libraries

## 📞 Support

If you have any questions or need help with the project, please:
- Open an issue on GitHub
- Contact me directly through Mail


