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

# Clean text function
def clean_text(text):
  text = str(text)
  text = re.sub(r'http\S+|www\S+', '', text)
  text = re.sub(r'[^\w\s\u0900-\u097F]', ' ', text)
  text = re.sub(r'\d+', '', text)
  text = re.sub(r'\s+', ' ', text).strip()
  return text

# Check input is valid news or random lines
def is_valid_news(raw_text, cleaned_text):
  if len(raw_text) > 0 and (len(cleaned_text) / len(raw_text)) < 0.5:
    return False
  if len(cleaned_text.split()) < 4:
    return False
  casual_words = [
      '123456789',
      'who are you',
      'hello',
      'hi',
      'how are you',
      'good morning',
      'good night',]

  for phrase in casual_words:
    if phrase in cleaned_text.lower():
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
