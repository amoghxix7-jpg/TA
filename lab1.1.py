import requests
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from wordcloud import WordCloud
import matplotlib.pyplot as plt

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

url = "https://en.wikipedia.org/wiki/Python_(programming_language)"
headers = {"User-Agent": "Mozilla/5.0"}
response = requests.get(url, headers=headers)
soup = BeautifulSoup(response.text, "html.parser")

paragraphs = [p.get_text() for p in soup.find_all("p") if p.get_text(strip=True)]
scraped_text = "\n".join(paragraphs)

print("✅ Paragraphs extracted:", len(paragraphs))
print("📄 Sample paragraph:", paragraphs[0][:200])

tokens = nltk.word_tokenize(scraped_text)

lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
lemmatized_tokens = [lemmatizer.lemmatize(w.lower()) for w in tokens if w.isalpha()]
stemmed_tokens = [stemmer.stem(w) for w in lemmatized_tokens]

stop_words = set(stopwords.words("english"))
filtered_words = [w for w in stemmed_tokens if w not in stop_words and len(w) > 2]

print("✅ Filtered words count:", len(filtered_words))
print("🔍 Sample words:", filtered_words[:20])

if filtered_words:
    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(" ".join(filtered_words))
    plt.figure(figsize=(12, 6))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word Cloud - Python Wikipedia Page")
    plt.show()

freq_dist = nltk.FreqDist(filtered_words)
top_words = freq_dist.most_common(30)

if top_words:
    labels, freqs = zip(*top_words)
    plt.figure(figsize=(12, 6))
    plt.bar(labels, freqs, color="skyblue")
    plt.xticks(rotation=90)
    plt.title("Top 30 Frequent Words - Python Wikipedia Page")
    plt.show()