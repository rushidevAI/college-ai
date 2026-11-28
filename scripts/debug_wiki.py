import wikipedia
wikipedia.set_lang("en")
try:
    page = wikipedia.page("Data structure", auto_suggest=False)
    print("URL:", page.url)
    print("LEN:", len(page.content))
    print(page.content[:200])
except Exception as e:
    print("ERR:", type(e).__name__, e)
    # try search
    print("search:", wikipedia.search("Data structure", results=3))