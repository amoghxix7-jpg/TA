# Import required libraries
import os
import requests
from bs4 import BeautifulSoup
import json
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from textblob import TextBlob
import string
import spacy
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Download necessary NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Define save folder and ensure it exists
folder_path = "/Users/amoghreddy/Documents/vs/txtanalytics"
os.makedirs(folder_path, exist_ok=True)

# Step I: Scrape Wikipedia Page
url = "https://en.wikipedia.org/wiki/India"
response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser")

# Extract title and paragraphs
title = soup.find("h1").text
paragraphs = soup.find_all("p")
content = "\n".join([para.text.strip() for para in paragraphs])

# Save raw content to JSON and TXT
raw_data = {"title": title, "content": content}
with open(os.path.join(folder_path, "india_wikipedia_raw.json"), "w", encoding="utf-8") as f_json:
    json.dump(raw_data, f_json, ensure_ascii=False, indent=4)

with open(os.path.join(folder_path, "india_wikipedia_raw.txt"), "w", encoding="utf-8") as f_txt:
    f_txt.write(f"{title}\n\n{content}")

# Step II: Preprocessing
tokens = word_tokenize(content)
tokens = [t for t in tokens if t.strip() and t not in string.punctuation]

# Step III: Lemmatization & Stemming
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
lemmatized = [lemmatizer.lemmatize(word) for word in tokens]
stemmed = [stemmer.stem(word) for word in lemmatized]

# Step IV: Spell Correction
corrected_tokens = [str(TextBlob(word).correct()) for word in lemmatized]

# Extract Sentences & Paragraphs
sentences = sent_tokenize(content)
paragraphs_cleaned = [p.text.strip() for p in soup.find_all("p") if p.text.strip()]

# POS Tagging
pos_tags = [nltk.pos_tag(word_tokenize(sent)) for sent in sentences]

# Named Entity Recognition
doc = nlp(content)
named_entities = [(ent.text, ent.label_) for ent in doc.ents]

# Generate Word Cloud
all_text = " ".join(corrected_tokens)
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_text)
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(folder_path, "india_wordcloud.png"))
plt.close()

# Save Processed Data to JSON
processed_data = {
    "title": title,
    "sentences": sentences,
    "paragraphs": paragraphs_cleaned,
    "tokens": tokens,
    "lemmatized": lemmatized,
    "stemmed": stemmed,
    "corrected_tokens": corrected_tokens,
    "pos_tags": pos_tags,
    "named_entities": named_entities
}

with open(os.path.join(folder_path, "india_wikipedia.json"), "w", encoding="utf-8") as f_json:
    json.dump(processed_data, f_json, ensure_ascii=False, indent=4)

# Save Summary to TXT
with open(os.path.join(folder_path, "india_wikipedia_processed.txt"), "w", encoding="utf-8") as f:
    f.write("Title:\n" + title + "\n\n")
    f.write("Sentences:\n" + "\n".join(sentences[:10]) + "\n\n")
    f.write("Tokens:\n" + " ".join(tokens[:100]) + "\n\n")
    f.write("Lemmatized:\n" + " ".join(lemmatized[:100]) + "\n\n")
    f.write("Stemmed:\n" + " ".join(stemmed[:100]) + "\n\n")
    f.write("Corrected Tokens:\n" + " ".join(corrected_tokens[:100]) + "\n\n")
    f.write("Named Entities:\n" + "\n".join([f"{ne[0]}: {ne[1]}" for ne in named_entities[:20]]) + "\n\n")
    f.write("POS Tags (first sentence):\n" + str(pos_tags[0]) + "\n")
