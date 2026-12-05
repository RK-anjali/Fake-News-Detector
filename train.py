import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# clean text
def clean_text(text):
  text = str(text)
  text = re.sub(r'http\S+|www\S+', '', text)
  text = re.sub(r'[^\w\s\u0900-\u097F]', ' ', text)
  text = re.sub(r'\d+', '', text)
  text = re.sub(r'\s+', ' ', text).strip()
  return text

# 1. Load Global News
df_global = pd.read_csv(
    'fake_or_real_news.csv', encoding='utf-8', encoding_errors='ignore')

df_global = df_global[['text', 'label']].copy()
df_global['label'] = df_global['label'].str.upper().map({'REAL': 1, 'FAKE': 0})

# 2. Load Indian News
df_india = pd.read_csv('IFND.csv', encoding='latin1', on_bad_lines='skip')
text_col = (
    'Statement' if 'Statement' in df_india.columns else df_india.columns[0])

label_col = 'Label' if 'Label' in df_india.columns else df_india.columns[-1]

df_india = df_india[[text_col, label_col]].copy()
df_india.columns = ['text', 'label']
df_india['label'] = (
    df_india['label']
    .astype(str)
    .str.upper()
    .map({'TRUE': 1, 'REAL': 1, '1': 1, 'FAKE': 0, 'FALSE': 0, '0': 0}))

# 3. Load Hindi CSV Files
df_h_true = pd.read_csv(
    'true_news.csv',
    encoding='utf-8',
    encoding_errors='ignore',
    on_bad_lines='skip',)

df_h_true = df_h_true.loc[:, ~df_h_true.columns.str.contains('^Unnamed')]
df_h_true['text'] = df_h_true.astype(str).agg(' '.join, axis=1)
df_h_true = df_h_true[['text']].copy()
df_h_true['label'] = 1

df_h_fake = pd.read_csv(
    'fake_news.csv',
    encoding='utf-8',
    encoding_errors='ignore',
    on_bad_lines='skip',)

df_h_fake = df_h_fake.loc[:, ~df_h_fake.columns.str.contains('^Unnamed')]
df_h_fake['text'] = df_h_fake.astype(str).agg(' '.join, axis=1)
df_h_fake = df_h_fake[['text']].copy()
df_h_fake['label'] = 0

# 4. Extra Hindi news Examples
extra_hindi = pd.DataFrame({
    'text': [
        ('खुशखबरी प्रधानमंत्री फ्री लैपटॉप योजना के तहत सभी छात्रों को मुफ्त'
        ' लैपटॉप मिल रहा है अभी लिंक पर क्लिक करें'),
        
        ('सरकार सभी नागरिकों के खाते में सीधे दस हजार रुपये भेज रही है फॉर्म'
         ' भरने के लिए नीचे दिए लिंक को दबाएं'),
        
        ('मुफ्त मोबाइल रिचार्ज योजना के तहत तीन महीने का रिचार्ज फ्री मिल'
         ' रहा है तुरंत शेयर करें'),
        
        ('व्हाट्सएप ने नया नियम लागू किया है इस मैसेज को दस लोगों को भेजें'
         ' वरना अकाउंट बंद हो जाएगा'),
        
        ('नोटबंदी के बाद अब दो हजार के नोट में जीपीएस चिप लगी है जिससे'
         ' सैटेलाइट से पता चल जाता है'),
        
        ('रात को बारह बजे के बाद कॉस्मिक किरणें धरती से टकराएंगी अपना मोबाइल'
         ' फोन स्विच ऑफ कर दें'),
        
        ('गर्म पानी में नींबू और बेकिंग सोडा मिलाकर पीने से कैंसर पूरी तरह'
         ' खत्म हो जाता है'),
        
        ('फ्री स्कूटी योजना में आवेदन करने के लिए अभी अपना आधार कार्ड और'
         ' बैंक डिटेल इस वेबसाइट पर डालें'),
        
        ('भारतीय रिज़र्व बैंक ने मौद्रिक नीति समीक्षा के बाद रेपो रेट में'
         ' कोई बदलाव नहीं करने का फैसला किया है'),
        
        ('भारतीय अंतरिक्ष अनुसंधान संगठन इसरो ने श्रीहरिकोटा से अपने नए'
         ' उपग्रह का सफल प्रक्षेपण किया'),
        
        ('संसद के मानसून सत्र में आज शिक्षा और स्वास्थ्य बजट पर विस्तार से'
         ' चर्चा की गई'),
        
        ('मौसम विभाग ने अगले चौबीस घंटों में उत्तर भारत के कई राज्यों में'
         ' भारी बारिश की चेतावनी जारी की है'),
        
        ('रेल मंत्रालय ने त्योहारों के मौसम में यात्रियों की सुविधा के लिए'
         ' विशेष ट्रेनें चलाने की घोषणा की'),
        
        ('केंद्रीय स्वास्थ्य मंत्रालय ने टीकाकरण अभियान को लेकर नए दिशा'
         ' निर्देश राज्यों को भेजे हैं'),
        
        ('सुप्रीम कोर्ट ने पर्यावरण प्रदूषण से जुड़ी याचिका पर सुनवाई करते'
         ' हुए सरकार से जवाब मांगा है'),
        
        ('भारत और ऑस्ट्रेलिया के बीच खेले गए क्रिकेट मैच में भारतीय टीम ने'
         ' शानदार जीत दर्ज की'),
    ]
    * 25,
    'label': [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1] * 25,})

# Combine all datasets
data = pd.concat(
    [df_global, df_india, df_h_true, df_h_fake, extra_hindi], ignore_index=True)

data.dropna(subset=['text', 'label'], inplace=True)
data['text'] = data['text'].apply(clean_text)
data = data[data['text'].str.len() > 10]

# Fixed Hindi check 
hindi_count = sum(1 for t in data['text'] if re.search('[\u0900-\u097F]', str(t)))

# 5. Split Data
X = data['text']
y = data['label'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 6. Convert text to numbers
vectorizer = TfidfVectorizer(
    max_features=20000, ngram_range=(1, 2), sublinear_tf=True)

X_train_num = vectorizer.fit_transform(X_train)
X_test_num = vectorizer.transform(X_test)

# 7. Train Models
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')
lr_model.fit(X_train_num, y_train)
print(
    '1. Logistic Regression Accuracy:'
    f' {round(accuracy_score(y_test, lr_model.predict(X_test_num)) * 100, 2)}%')

dt_model = DecisionTreeClassifier(max_depth=35, class_weight='balanced')
dt_model.fit(X_train_num, y_train)
print('2. Decision Tree Accuracy:      '
    f' {round(accuracy_score(y_test, dt_model.predict(X_test_num)) * 100, 2)}%')

gd_model = SGDClassifier(
    loss='log_loss', max_iter=1000, class_weight='balanced')

gd_model.fit(X_train_num, y_train)
print('3. Gradient Descent Accuracy:   '
    f' {round(accuracy_score(y_test, gd_model.predict(X_test_num)) * 100, 2)}%')

# 8. Save Models
joblib.dump(vectorizer, 'vectorizer.pkl')
joblib.dump(lr_model, 'logistic_model.pkl')
joblib.dump(dt_model, 'tree_model.pkl')
joblib.dump(gd_model, 'gradient_model.pkl')

print("all models are train ")
