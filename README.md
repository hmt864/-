# 醫療數據處理 
## 專案簡介 (Project Overview)
這個專案主要功能是從雲端資料庫（Google BigQuery）撈取原始資料，並使用 Python 進行資料清洗、結構轉換與特徵工程，最後整理出 **693 筆去識別化的核心臨床生理與問卷數據**。

---

## 使用工具與技術 (Tech Stack)
* **資料撈取：** Google BigQuery (SQL), 系統環境變數配置 (`%env`)
* **資料處理：** Python, `pandas`, `numpy`, `pandasql` (在 Python 裡寫 SQL 的工具)
* **邏輯與流程控制：** `scikit-learn` (Pipeline 流程封裝), `shap` (特徵量化)

---

## 資料流向與處理步驟 (Data Flow)
這隻腳本的資料處理流程非常單純直觀，主要分為三個階段：
1. **Extract (撈取)：** 透過 SQL 語法從雲端 BigQuery 撈出需要的資訊，只抓身高、體重與血壓等核心欄位，避免拉回不必要的髒資料。
2. **Transform (轉換)：** * 在主記憶體中將生理量測與問卷資料進行聯結（INNER JOIN）。
   * 把問卷的文字回答（如 Excellent, Good）轉換成分數。
   * 剔除 Null，檢查是否有重複紀錄。
3. **Load (產出)：** 確保每個病患的主鍵（person_id）唯一且無重複，整理出乾淨的資料表供後續使用。

---

## 核心程式碼實作 (Core Code)

為了保持 GitHub 頁面整潔，我將各個步驟的程式碼進行了折疊，點擊展開即可檢視具體的邏輯：

### 1. 雲端資料庫安全撈取 (Secure Cloud Data Ingestion)
* 用系統環境變數讀取。並在雲端先用 SQL 做好初步篩選，節省傳輸時間。

<details>
<summary><b>點擊展開：檢視程式碼</b></summary>

```python
import pandas as pd

# 安全控管：自系統環境變數中動態獲取雲端資料庫的專案 ID，保護敏感資訊
dataset = %env WORKSPACE_CDR

# 撰寫 SQL 語法：先在雲端過濾出需要的生理量測項目
calculated_pm_df = pd.read_gbq(f'''
    SELECT DISTINCT 
        person_id, 
        measurement_source_value, 
        value_as_number 
    FROM `{dataset}.measurement` 
    WHERE LOWER(measurement_source_value) IN (
        'weight', 
        'height', 
        'waist-circumference-mean',
        'hip-circumference-mean',
        'heart-rate-mean',
        'blood-pressure-diastolic-mean',
        'blood-pressure-systolic-mean'
    )
''')

# 將長表格轉為寬表格，讓每個人只有一筆紀錄，各個量測項目變成獨立欄位
pm_df = calculated_pm_df.pivot(
    index=['person_id'], 
    columns='measurement_source_value', 
    values='value_as_number'
).reset_index()


```
</details>

### 2. 資料表連接與 BMI 計算 (Data Join & Feature Engineering)
* 在 Python 中使用 `pandasql` 語法進行 `INNER JOIN`，並利用 NumPy 進行向量化數學運算以計算 BMI，最後主動刪除不需要的欄位。

<details>
<summary><b>點擊展開：檢視程式碼</b></summary>

```python
from pandasql import sqldf
import numpy as np
import pandas as pd

# 使用 SQL 語法將問卷數據（health_self_rate）與生理數據（pm_df）串聯起來
BMI_df = sqldf("""
    SELECT DISTINCT 
        health_self_rate.person_id, 
        height, 
        weight 
    FROM health_self_rate
    INNER JOIN pm_df 
        ON health_self_rate.person_id = pm_df.person_id
""")

# 清理資料：刪除身高或體重有遺漏值（Null）的資料列
BMI_df = BMI_df.dropna(subset=['height', 'weight'])

# 特徵工程：計算 BMI（體重 / 身高公尺平方），並四捨五入到小數點後兩位
BMI_df['BMI'] = round(BMI_df['weight'] / (BMI_df['height'] * BMI_df['height'] / 10000), 2)

# 移除不需要的身高與體重原始欄位，保持資料表乾淨
BMI_df.drop(columns=['weight', 'height'], inplace=True)
```
</details>

### 3. 問卷類別資料轉換與資料聚合 (Data Cleaning & Groupby)
* 使用 `.map()` 將類別文字轉成數值，方便後續計算；並練習用 `groupby()` 搭配 `max()` 來處理重複觀測值，確保每個病患的主鍵唯一性。

<details>
<summary><b>點擊展開：檢視程式碼</b></summary>

```python
import pandas as pd

# 使用字典映射，將問卷的文字回答轉換為數值分數
social_satisfaction['social_satisfaction_score'] = social_satisfaction['answer'].map({
    'Social Satisfaction: Excellent': 5,
    'Social Satisfaction: Very Good': 4,
    'Social Satisfaction: Good': 3,
    'Social Satisfaction: Fair': 2,
    'Social Satisfaction: Poor': 1
})

# 刪除填答不完整（出現 Null）的無效資料
social_satisfaction = social_satisfaction.dropna(subset=['social_satisfaction_score'])

# 處理重複資料：用 groupby 聚合，只要病患有任何一次回答過 "Self" (值為 1)，最大值就會是 1
sleep_apnea = sleep_apnea.groupby("person_id", as_index=False)["slp_apnea"].max()
```
</details>

### 4. 根據模型類型進行邏輯分流 
* 撰寫具備彈性的自訂函式，利用 `if-else` 控制流動態判斷傳入的模型架構，並自動套用對應的處理邏輯（如樹狀模型與線性模型的不同處理）。

<details>
<summary><b>點擊展開：檢視程式碼</b></summary>

```python
import numpy as np
import matplotlib.pyplot as plt
import shap

def generate_shap_plot(name, model, X_test, feature_names=None):
    """
    用 if-else 控制流判斷模型架構，並針對不同模型選擇適當的 SHAP 解釋器。
    """
    plt.figure(figsize=(10, 8))
    
    # 從 scikit-learn Pipeline 中取出分類器物件
    classifier = model.named_steps['classifier']
    
    # 情況 A：如果是樹狀模型（如 Decision Tree, Random Forest, XGBoost）
    if name in ("Decision Tree", "Random Forest", "XGBoost"):
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_test)
        
        # 如果回傳是 list（多分類情況），鎖定二元分類的類別
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        shap_values = np.array(shap_values)
        
    # 情況 B：如果是線性或距離敏感模型（如 Logistic Regression, SVC）
    elif name in ("Logistic Regression", "SVC"):
        # 確認是否有進行標準化，避免特徵尺度影響權重值
        if 'scaler' in model.named_steps:
            X_test_scaled = model.named_steps['scaler'].transform(X_test)
        else:
            X_test_scaled = X_test
        explainer = shap.LinearExplainer(classifier, X_test_scaled)
        shap_values = explainer.shap_values(X_test_scaled)
        
    # 調整矩陣維度，確保符合繪圖格式
    if shap_values.ndim > 2:
        shap_values = shap_values[:, :, 1]
        
    # 產出分析圖表
    shap.summary_plot(shap_values, X_test, plot_type="bar", feature_names=feature_names, show=False)
    plt.title(f"{name} SHAP Analysis", fontsize=14)
    plt.tight_layout()
    return plt
```
</details>

---

## 資料防錯檢查與基本表現 (Data Quality & Performance)
為了確保寫出來的程式碼具有基本品質，腳本中也實作了資料健全性檢查：
* **主鍵唯一性：** 在資料合併的核心節點使用 `person_id.duplicated().sum() == 0`，確保每個人只有一筆紀錄，防止重複的髒資料。
* **區分訓練與測試集：** 為了客觀評估模型，在切分資料（80% 訓練集、20% 測試集）後，僅對訓練集進行不平衡樣本調整（SMOTE），確保測試集保持絕對獨立，避免資料外洩（Data Leakage）。

以下是專案執行後，基本評估腳本輸出的多模型指標比較（主要鎖定在平衡分類準確率與召回率 Recall）：

| 評估模型 | 準確率 (Accuracy) | 精準率 (Precision) | 召回率 (Recall) | 曲線下面積 (ROC AUC) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | 0.7340 | 0.7300 | **0.7857** | **0.8270** |
| **Logistic Regression**| **0.7630** | 0.7700 | 0.7700 | 0.7700 |
| **XGBoost** | 0.7120 | 0.7180 | 0.7280 | 0.7250 |
| **SVC (Linear Kernel)** | 0.7560 | **0.7727** | 0.7580 | 0.7620 |

---
