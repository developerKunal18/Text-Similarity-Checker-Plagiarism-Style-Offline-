from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def read_text(prompt):
    print(prompt)
    lines = []
    while True:
        line = input()
        if line.strip() == "":
            break
        lines.append(line)
    return " ".join(lines)

def main():
    print("🧬 Text Similarity Checker \n")
    print("Enter text 1 (press ENTER twice to finish):")
    text1 = read_text("")

    print("\nEnter text 2 (press ENTER twice to finish):")
    text2 = read_text("")

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([text1, text2])

    similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    percent = similarity * 100

    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    common = words1.intersection(words2)

    print("\n📊 Results")
    print("-" * 30)
    print(f"Similarity Score: {percent:.2f}%")
    print(f"Common Words ({len(common)}):")
    print(", ".join(list(common)[:20]))

if __name__ == "__main__":
    main()
