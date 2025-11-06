import pandas as pd
import xgboost as xgb
import re
from flask import Flask, render_template, request
import os

# --------------------------------------------------------------------------
# 步骤 1 & 2: 初始化 Flask 和加载模型
# --------------------------------------------------------------------------

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_ROOT, 'xgb_model.json')


app = Flask(__name__) # 初始化 Flask 应用

# 这是你训练模型时使用的10个最终特征
FEATURES_LIST = [
    'SAT1_INCLINATION', 'SAT1_OBJECT_TYPE_DEBRIS', 'SAT1_RCS_LARGE', 
    'SAT1_RCS_SMALL', 'SAT2_COUNTRY_CIS', 'SAT2_COUNTRY_UNKNOWN', 
    'SAT2_INCLINATION', 'SAT2_PERIOD', 'SAT2_RCS_LARGE', 'SAT2_RCS_SMALL'
]

def load_model():
    """加载XGBoost模型并修复 base_score"""
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    try:
        if isinstance(model.base_score, list):
            model.base_score = float(model.base_score[0]) 
        elif isinstance(model.base_score, str):
            cleaned_score_str = re.search(r'\[(.*?)\]', model.base_score).group(1)
            model.base_score = float(cleaned_score_str)
        elif model.base_score is None:
             model.base_score = 0.5
    except Exception:
        model.base_score = 0.55562806
        
    print(f"Flask 加载模型成功, 修复后的 base_score: {model.base_score}")
    return model

model = load_model()


# --------------------------------------------------------------------------
# 步骤 3 & 4: 定义路由和处理数据
# --------------------------------------------------------------------------

@app.route('/')
def home():
    """渲染主页 (index.html)"""
    # 渲染一个空模板，让 HTML 使用默认值
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """处理来自表单的 POST 请求"""
    
    # 1. 从表单中获取数据
    input_data = {
        'SAT1_INCLINATION': float(request.form['SAT1_INCLINATION']),
        'SAT1_OBJECT_TYPE_DEBRIS': int(request.form['SAT1_OBJECT_TYPE_DEBRIS']),
        'SAT1_RCS_LARGE': int(request.form['SAT1_RCS_LARGE']),
        'SAT1_RCS_SMALL': int(request.form['SAT1_RCS_SMALL']),
        'SAT2_INCLINATION': float(request.form['SAT2_INCLINATION']),
        'SAT2_PERIOD': float(request.form['SAT2_PERIOD']),
        'SAT2_COUNTRY_CIS': int(request.form['SAT2_COUNTRY_CIS']),
        'SAT2_COUNTRY_UNKNOWN': int(request.form['SAT2_COUNTRY_UNKNOWN']),
        'SAT2_RCS_LARGE': int(request.form['SAT2_RCS_LARGE']),
        'SAT2_RCS_SMALL': int(request.form['SAT2_RCS_SMALL']),
    }

    # 2. 转换为 DataFrame
    input_df = pd.DataFrame([input_data])[FEATURES_LIST]

    # 3. 进行预测
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1] 

    # 4. 将用户输入的数据 (input_data) 传回给模板
    return render_template('index.html', 
                           prediction_result=int(prediction), 
                           probability_result=f"{probability:.2%}",
                           form_data=input_data) # <-- 把数据传回去

# --------------------------------------------------------------------------
# 步骤 5: 运行应用
# --------------------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True)