import requests
from bs4 import BeautifulSoup
import pandas as pd
from sqlalchemy import create_engine

engine = create_engine("postgresql://postgres:password@localhost:5432/mydatabase")

final_clean_ratings = []
clean_prices = []
clean_titles = []
clean_ratings = []

for page in range(1, 51):
    url = f"https://books.toscrape.com/catalogue/page-{page}.html"
    response = requests.get(url)
    response.encoding="utf-8"

    soup = BeautifulSoup(response.text, "html.parser")

    all_prices = soup.find_all("p", class_="price_color")

    for price in all_prices:
        clean_prices.append(float(price.text.replace("£", "")))

    all_tags = soup.find_all("h3")

    for tag in all_tags:
        clean_titles.append(tag.find("a")["title"])

    all_ratings = soup.find_all("p", class_="star-rating")

    for rating in all_ratings:
        clean_ratings.append(rating["class"][1])

word_to_num_dict = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5
}

for rating in clean_ratings:
    if rating in word_to_num_dict:
        final_clean_ratings.append(word_to_num_dict[rating])



data = {
    "titles": clean_titles,
    "prices": clean_prices,
    "ratings": final_clean_ratings
}

df = pd.DataFrame(data)
df.to_csv("books.csv", index=False, encoding="utf-8")
print(df)
print(engine)

df.to_sql("books", engine, if_exists="replace", index=False)




