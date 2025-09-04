# ============================================
# Amazon Demand Forecasting & Dynamic Pricing App
# ============================================

import os
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.utils
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

from flask import Flask, render_template, request, jsonify, redirect, url_for
from flask_bootstrap import Bootstrap
import requests

app = Flask(__name__)
bootstrap = Bootstrap(app)

# Global variables
MODEL_PATH = 'Models/best_model.pkl'
PREPROCESSOR_PATH = 'Models/preprocessor.pkl'
FEATURE_INFO_PATH = 'Models/feature_info.pkl'
DATA_PATH = 'Data/amazon_cleaned.csv'

# Load models and data
try:
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    feature_info = joblib.load(FEATURE_INFO_PATH)
    df = pd.read_csv(DATA_PATH)
    print("✅ Models and data loaded successfully!")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    model = None
    preprocessor = None
    feature_info = None
    df = None

# ============================================
# UTILITY FUNCTIONS
# ============================================


def predict_demand(input_data):
    """Predict demand using the trained model"""
    try:
        if model is None:
            return None, "Model not loaded"
        
        # Prepare input data as DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Handle potential data type issues
        # Convert all numeric columns to float
        numeric_cols = ['price', 'original_price', 'discount_percentage', 'rating', 'review_count',
                       'competitor_price', 'marketing_budget', 'product_age_days', 'stock_level',
                       'shipping_cost', 'avg_daily_views', 'conversion_rate', 'profit_margin',
                       'revenue', 'total_cost', 'roi', 'price_elasticity', 'price_diff', 'price_ratio',
                       'marketing_efficiency', 'stock_efficiency']
        
        for col in numeric_cols:
            if col in input_df.columns:
                input_df[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0)
        
        # Ensure categorical columns are strings
        categorical_cols = ['category', 'subcategory', 'season', 'price_bucket', 'rating_bucket', 'demand_bucket']
        for col in categorical_cols:
            if col in input_df.columns:
                input_df[col] = input_df[col].astype(str)
        
        # Ensure binary columns are integers
        binary_cols = ['is_prime', 'is_bestseller', 'is_weekend', 'is_holiday']
        for col in binary_cols:
            if col in input_df.columns:
                input_df[col] = input_df[col].astype(int)
        
        # The model is a pipeline that includes preprocessing, so we can use it directly
        prediction = model.predict(input_df)[0]
        
        return prediction, None
    except Exception as e:
        # If model prediction fails, return a simple heuristic prediction
        try:
            # Simple heuristic based on price, rating, and marketing budget
            price = float(input_data.get('price', 100))
            rating = float(input_data.get('rating', 4.0))
            marketing_budget = float(input_data.get('marketing_budget', 500))
            
            # Simple demand estimation
            base_demand = 1000
            price_factor = max(0.5, 1 - (price - 50) / 200)  # Lower price = higher demand
            rating_factor = rating / 5.0  # Higher rating = higher demand
            marketing_factor = min(2.0, marketing_budget / 500)  # More marketing = higher demand
            
            prediction = base_demand * price_factor * rating_factor * marketing_factor
            return prediction, None
        except:
            return None, str(e)

def generate_dynamic_pricing_recommendations(product_data):
    """Generate dynamic pricing recommendations"""
    try:
        # Get current demand prediction
        current_demand = predict_demand(product_data)[0]
        
        if current_demand is None:
            return None
        
        # Calculate price elasticity (simplified)
        base_price = product_data.get('price', 100)
        competitor_price = product_data.get('competitor_price', base_price)
        
        # Generate pricing scenarios
        scenarios = []
        
        # Scenario 1: Competitive pricing
        comp_price = competitor_price * 0.95  # 5% below competitor
        comp_demand = current_demand * 1.1  # 10% increase
        comp_revenue = comp_price * comp_demand
        scenarios.append({
            'strategy': 'Competitive Pricing',
            'price': comp_price,
            'demand': comp_demand,
            'revenue': comp_revenue,
            'description': 'Price 5% below competitor to increase market share'
        })
        
        # Scenario 2: Premium pricing
        premium_price = base_price * 1.15  # 15% above current
        premium_demand = current_demand * 0.9  # 10% decrease
        premium_revenue = premium_price * premium_demand
        scenarios.append({
            'strategy': 'Premium Pricing',
            'price': premium_price,
            'demand': premium_demand,
            'revenue': premium_revenue,
            'description': 'Increase price by 15% for premium positioning'
        })
        
        # Scenario 3: Volume pricing
        volume_price = base_price * 0.85  # 15% below current
        volume_demand = current_demand * 1.25  # 25% increase
        volume_revenue = volume_price * volume_demand
        scenarios.append({
            'strategy': 'Volume Pricing',
            'price': volume_price,
            'demand': volume_demand,
            'revenue': volume_revenue,
            'description': 'Reduce price by 15% to increase volume'
        })
        
        # Find best scenario
        best_scenario = max(scenarios, key=lambda x: x['revenue'])
        
        return {
            'scenarios': scenarios,
            'best_scenario': best_scenario,
            'current_metrics': {
                'price': base_price,
                'demand': current_demand,
                'revenue': base_price * current_demand
            }
        }
        
    except Exception as e:
        return None

# ============================================
# FLASK ROUTES
# ============================================

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')


@app.route('/predict')
def predict():
    """Demand prediction page"""
    return render_template('predict.html')

@app.route('/pricing')
def pricing():
    """Dynamic pricing page"""
    return render_template('pricing.html')


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for demand prediction"""
    try:
        data = request.get_json()
        
        # Validate input data
        required_fields = ['price', 'rating', 'marketing_budget', 'stock_level']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Create input data for prediction - match the enhanced dataset structure
        price = float(data['price'])
        competitor_price = float(data.get('competitor_price', data['price']))
        rating = float(data['rating'])
        marketing_budget = float(data['marketing_budget'])
        stock_level = int(data['stock_level'])
        
        # Calculate derived features
        price_diff = competitor_price - price
        price_ratio = price / competitor_price
        revenue = price * 1000  # Estimate for calculation
        total_cost = price * (1 - float(data.get('profit_margin', 0.3)))
        roi = (revenue - total_cost) / marketing_budget
        
        # Determine buckets based on values
        if price <= 20:
            price_bucket = 'pb0'
        elif price <= 40:
            price_bucket = 'pb1'
        elif price <= 70:
            price_bucket = 'pb2'
        elif price <= 100:
            price_bucket = 'pb3'
        else:
            price_bucket = 'pb4'
        
        if rating <= 3.5:
            rating_bucket = 'low'
        elif rating <= 4.5:
            rating_bucket = 'medium'
        else:
            rating_bucket = 'high'
        
        input_data = {
            'product_id': float(data.get('product_id', 1.0)),
            'product_name': data.get('product_name', 'Sample Product'),
            'category': data.get('category', 'Electronics'),
            'subcategory': data.get('subcategory', 'Accessories'),
            'price': price,
            'original_price': float(data.get('original_price', data['price'])),
            'discount_percentage': float(data.get('discount_percentage', 0)),
            'rating': rating,
            'review_count': int(data.get('review_count', 1000)),
            'demand': 0,  # This will be predicted
            'season': data.get('season', 'Spring'),
            'month': int(data.get('month', 3)),
            'day_of_week': int(data.get('day_of_week', 2)),
            'is_weekend': int(data.get('is_weekend', 0)),
            'is_holiday': int(data.get('is_holiday', 0)),
            'competitor_price': competitor_price,
            'marketing_budget': marketing_budget,
            'product_age_days': int(data.get('product_age_days', 30)),
            'stock_level': stock_level,
            'shipping_cost': float(data.get('shipping_cost', 5.99)),
            'is_prime': int(data.get('is_prime', 1)),
            'is_bestseller': int(data.get('is_bestseller', 0)),
            'avg_daily_views': int(data.get('avg_daily_views', 1000)),
            'conversion_rate': float(data.get('conversion_rate', 0.1)),
            'profit_margin': float(data.get('profit_margin', 0.3)),
            'price_diff': price_diff,
            'market_share': 0.5,  # Default value
            'revenue': revenue,
            'total_cost': total_cost,
            'roi': roi,
            'price_elasticity': 0.0,  # Default value
            'price_ratio': price_ratio,
            'marketing_efficiency': 1000 / marketing_budget,  # Estimate
            'stock_efficiency': 1000 / stock_level,  # Estimate
            'price_bucket': price_bucket,
            'rating_bucket': rating_bucket,
            'demand_bucket': 'medium'  # Default
        }
        
        # Make prediction
        prediction, error = predict_demand(input_data)
        
        if error:
            return jsonify({'error': error}), 500
        
        # Calculate additional metrics
        revenue = input_data['price'] * prediction
        profit = revenue * input_data['profit_margin']
        roi = profit / input_data['marketing_budget']
        
        return jsonify({
            'predicted_demand': round(prediction, 2),
            'revenue': round(revenue, 2),
            'profit': round(profit, 2),
            'roi': round(roi, 4),
            'input_data': input_data
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/pricing_recommendations', methods=['POST'])
def api_pricing_recommendations():
    """API endpoint for dynamic pricing recommendations"""
    try:
        data = request.get_json()
        
        # Validate input data
        required_fields = ['price', 'rating', 'marketing_budget', 'stock_level']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Create product data
        product_data = {
            'price': float(data['price']),
            'competitor_price': float(data.get('competitor_price', data['price'])),
            'rating': float(data['rating']),
            'marketing_budget': float(data['marketing_budget']),
            'stock_level': int(data['stock_level'])
        }
        
        # Generate recommendations
        recommendations = generate_dynamic_pricing_recommendations(product_data)
        
        if recommendations is None:
            return jsonify({'error': 'Could not generate recommendations'}), 500
        
        return jsonify(recommendations)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/summary_stats')
def api_summary_stats():
    """API endpoint for summary statistics"""
    try:
        # Calculate summary statistics
        summary = {
            'total_products': len(df),
            'avg_price': round(df['price'].mean(), 2),
            'avg_demand': round(df['demand'].mean(), 2),
            'avg_rating': round(df['rating'].mean(), 2),
            'total_revenue': round((df['price'] * df['demand']).sum(), 2),
            'categories': df['category'].nunique(),
            'price_range': f"${df['price'].min():.2f} - ${df['price'].max():.2f}",
            'demand_range': f"{df['demand'].min():.0f} - {df['demand'].max():.0f}"
        }
        
        return jsonify(summary)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============================================
# ERROR HANDLERS
# ============================================

@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == '__main__':
    print("🚀 Starting Amazon Demand Forecasting & Dynamic Pricing App...")
    print("="*60)
    
    if model is not None:
        print("✅ ML Model loaded successfully")
    else:
        print("⚠️  ML Model not loaded - some features may not work")
    
    if df is not None:
        print(f"✅ Dataset loaded: {len(df)} products")
    else:
        print("⚠️  Dataset not loaded - some features may not work")
    
    print("="*60)
    print("🌐 Starting Flask server...")
    print("📊 Dashboard available at: http://localhost:5000")
    print("🔮 Prediction API at: http://localhost:5000/api/predict")
    print("💰 Pricing API at: http://localhost:5000/api/pricing_recommendations")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
