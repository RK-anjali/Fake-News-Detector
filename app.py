import base64
import re
import joblib
import streamlit as st

# Load models
vectorizer = joblib.load('vectorizer.pkl')
lr_model = joblib.load('logistic_model.pkl')
dt_model = joblib.load('tree_model.pkl')
gd_model = joblib.load('gradient_model.pkl')
#Set background image
def set_background(image_file):
  with open(image_file, 'rb') as f:
    data = base64.b64encode(f.read()).decode()

  page_bg = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{data}");
        background-size: cover;
        background-position: center;
    }}

    /* Text */
    h1, h2, h3, p, label, span, div {{
        color: #000000 !important;
        font-weight: bold !important;
    }}

    /*White box for input news */
    textarea {{
        background-color: rgba(255, 255, 255, 0.9) !important;
        color: #000000 !important;
        font-weight: bold !important;
        font-size: 16px !important;
        border: 1px solid #cccccc !important;
    }}

    /*Button */
    .stButton > button {{
        background-color: rgba(255, 255, 255, 0.95) !important;
        color: #000000 !important;
        font-weight: bold !important;
        font-size: 18px !important;
        border: 1px solid #cccccc !important;
        padding: 10px 25px !important;
    }}
    </style>
    """
  st.markdown(page_bg, unsafe_allow_html=True)

# Set background
set_background('bg.jpg')
# Common words to remove (Stopwords)
stop_words = [
    'the', 'is', 'in', 'and', 'to', 'of', 'a', 'for', 'on', 'with',
    'है', 'हैं', 'का', 'की', 'के', 'को', 'में', 'से', 'ने', 'और', 'यह', 'भी']

# Clean text function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^\w\s\u0900-\u097F]', ' ', text)
    text = re.sub(r'\d+', '', text)

    # Remove stopwords
    words = text.split()
    words = [w for w in words if w not in stop_words]

    return ' '.join(words).strip()
# Check input is valid news or random lines
def is_valid_news(raw_text, cleaned_text):
    if len(raw_text) > 0 and (len(cleaned_text) / len(raw_text)) < 0.4:
        return False
    if len(cleaned_text.split()) < 3:
        return False
    casual_words = [
        '123456789',
        'who are you',
        'hello',
        'hi',
        'how are you',
        'good morning',
        'good night',
        'kya kar rahe ho',
    ]
    raw_words = re.findall(r'\w+', raw_text.lower())
    for phrase in casual_words:
        if ' ' in phrase:
            if phrase in raw_text.lower():
                return False
        else:
            if phrase in raw_words:
                return False
    return True

# Head line 
st.markdown(
    "<h1 style='text-align: center; font-family: cursive; font-weight: bold;"
    " color: #000000; font-size: 50px;'>Fake News Detector</h1>",
    unsafe_allow_html=True,)

# News input box 
user_news = st.text_area('Write or Paste News Here:', height=150)
# Button 
if st.button('Check News'):
  if user_news.strip() == '':
    st.warning('Please enter some news text first.')
  else:
    cleaned = clean_text(user_news)

    if not is_valid_news(user_news, cleaned):
      st.markdown(
          "<h2 style='color: #000000; font-weight: bold; background-color:"
          ' rgba(255,255,255,0.85); padding: 15px; border-radius: 8px;\'>Result:'
          ' FAKE NEWS (Invalid text or chat)</h2>',
          unsafe_allow_html=True,
      )
    else:
      news_num = vectorizer.transform([cleaned])
      pred_lr = lr_model.predict(news_num)[0]
      pred_dt = dt_model.predict(news_num)[0]
      pred_gd = gd_model.predict(news_num)[0]

      total_votes = pred_lr + pred_dt + pred_gd

      if total_votes >= 2:
        st.markdown(
            "<h2 style='color: #000000; font-weight: bold; background-color:"
            ' rgba(255,255,255,0.85); padding: 15px; border-radius:'
            " 8px;'>Result: REAL NEWS</h2>",
            unsafe_allow_html=True,
        )
      else:
        st.markdown(
            "<h2 style='color: #000000; font-weight: bold; background-color:"
            ' rgba(255,255,255,0.85); padding: 15px; border-radius:'
            " 8px;'>Result: FAKE NEWS</h2>",
            unsafe_allow_html=True,)
