import re
import joblib

# 1. Load models
vectorizer = joblib.load('vectorizer.pkl')
lr_model = joblib.load('logistic_model.pkl')
dt_model = joblib.load('tree_model.pkl')
gd_model = joblib.load('gradient_model.pkl')

# Cleaning text function
def clean_text(text):
  text = str(text)
  text = re.sub(r'http\S+|www\S+', '', text)
  text = re.sub(r'[^\w\s\u0900-\u097F]', ' ', text)
  text = re.sub(r'\d+', '', text)
  text = re.sub(r'\s+', ' ', text).strip()
  return text

# Check if input is actually news or just random lines
def is_valid_news(raw_text, cleaned_text):
  # 1. Check if too many special characters or emojis exist
  if len(raw_text) > 0 and (len(cleaned_text) / len(raw_text)) < 0.5:
    return False

  # 2. Check if text has less than 4 random words 
  words = cleaned_text.split()
  if len(words) < 4:
    return False

  # 3. Check for casual personal chat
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
  for phrase in casual_words:
    if phrase in cleaned_text.lower():
      return False

  return True

# Main function for check news
def check_news(news_text):
  cleaned = clean_text(news_text)

  # check it is a news sentence
  if not is_valid_news(news_text, cleaned):
    print('\n--- Model RESULT ---')
    print('Status: Input is random text, chat, emojis, or symbols (Not News).')
    print('>>> FINAL RESULT: This looks like FAKE News.')
    return

  # Convert text to numbers and ask to models
  news_num = vectorizer.transform([cleaned])

  pred_lr = lr_model.predict(news_num)[0]
  pred_dt = dt_model.predict(news_num)[0]
  pred_gd = gd_model.predict(news_num)[0]

  print('\n--- Model Results ---')
  print('Logistic Regression:', 'REAL' if pred_lr == 1 else 'FAKE')
  print('Decision Tree:      ', 'REAL' if pred_dt == 1 else 'FAKE')
  print('Gradient Descent:   ', 'REAL' if pred_gd == 1 else 'FAKE')

  total_votes = pred_lr + pred_dt + pred_gd
  if total_votes >= 2:
    print('>>> FINAL RESULT: This news looks REAL.')
  else:
    print('>>> FINAL RESULT: This news looks FAKE.')

# Keep asking user for news until they type exit
print('=== Fake News Detector ===')
while True:
  user_news = input("\nEnter news (type 'exit' for stop): ")
  if user_news.lower() == 'exit':
      print("THANK YOU")
      break
  check_news(user_news)
