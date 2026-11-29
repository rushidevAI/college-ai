"""Web crawler (Plan B): controlled Wikipedia batches with stop/resume."""
import os, sys, time, json, hashlib
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from rag.crawler.state import load_queue, save_queue, load_visited, save_visited
import yaml


def load_config():
    cfg_path = os.path.join(os.path.dirname(__file__), "config", "crawler.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_article(topic):
    import requests, urllib.parse
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts|links",
        "explaintext": "1",
        "pllimit": "max",
        "titles": topic,
        "format": "json",
    }
    headers = {"User-Agent": "CollegeAgentBot/1.0 (educational; contact: rushidevAI)"}
    try:
        r = requests.get(url, params=params, headers=headers, timeout=30)
        r.raise_for_status()
        data = r.json()
        pages = data["query"]["pages"]
        page = list(pages.values())[0]
        if "missing" in page:
            return None, "page missing"
        content = page.get("extract", "")
        title = page.get("title", topic)
        links = [l["title"] for l in page.get("links", [])]
        # build a simple object
        class P:
            pass
        p = P()
        p.content = content
        p.title = title
        p.url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        p.links = links
        return p, None
    except Exception as e:
        return None, str(e)


def clean_html_text(text):
    # wikipedia.page.content is already plain text
    import re
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def crawl(resume=True):
    cfg = load_config()
    limits = cfg["limits"]
    max_pages = limits["max_pages"]
    max_depth = limits["max_depth"]
    delay = limits["delay_seconds"]
    batch_size = limits["batch_size"]
    licence = cfg["licence"]

    queue = load_queue() if resume else []
    visited = load_visited() if resume else set()
    if not queue:
        for t in cfg["seed_topics"]:
            queue.append({"topic": t, "depth": 0})
        save_queue(queue)

    from rag.ingestion.cleaners import clean_text
    from rag.ingestion.chunkers import chunk_text
    from rag.embeddings import Embedder
    from rag.vector_db import ChromaStore

    store = ChromaStore()
    embedder = Embedder()
    batch_chunks = []
    batch_metas = []
    pages_fetched = 0

    while queue and pages_fetched < max_pages:
        item = queue.pop(0)
        topic = item["topic"]
        depth = item.get("depth", 0)
        if topic in visited:
            save_queue(queue)
            continue
        print(f"Fetching: {topic} (depth {depth})")
        page, err = fetch_article(topic)
        if err:
            print(f"  error: {err}")
            visited.add(topic)
            save_visited(visited)
            save_queue(queue)
            time.sleep(delay)
            continue
        text = clean_text(clean_html_text(page.content))
        url = page.url
        # metadata
        file_id = hashlib.md5(url.encode()).hexdigest()
        # chunk
        chunks = chunk_text(text)
        for c in chunks:
            meta = {
                "type": "web",
                "source": "wikipedia",
                "topic": topic,
                "url": url,
                "date": datetime.now().isoformat(),
                "licence": licence,
                "access_role": "public",
                "course": "", "semester": "", "subject": "", "year": "",
                "source_path": url,
                "file_id": file_id,
                "last_modified": datetime.now().isoformat(),
            }
            batch_chunks.append(c)
            batch_metas.append(meta)

        visited.add(topic)
        pages_fetched += 1
        save_visited(visited)
        save_queue(queue)

        # link expansion (only Wikipedia articles, stay on allowed domain)
        if depth < max_depth:
            for link in (page.links or [])[:5]:
                # Only follow links that look like Wikipedia article titles
                if not link or len(link) > 100:
                    continue
                if link not in visited and len(queue) < max_pages * 2:
                    queue.append({"topic": link, "depth": depth + 1})

        # batch flush
        if len(batch_chunks) >= batch_size * 3 or pages_fetched % batch_size == 0:
            if batch_chunks:
                flush_batch(store, embedder, batch_chunks, batch_metas)
                batch_chunks = []
                batch_metas = []

        time.sleep(delay)

    # flush remaining
    if batch_chunks:
        flush_batch(store, embedder, batch_chunks, batch_metas)

    print(f"Done. Pages fetched: {pages_fetched}. Visited: {len(visited)}. Queue remaining: {len(queue)}.")


def flush_batch(store, embedder, chunks, metas):
    import json
    vecs = embedder.embed(chunks)
    col = store.collection("external_wikipedia")
    ids = [f"wiki_{m['file_id']}_{i}" for i, m in enumerate(metas)]
    # clean metadata
    clean_meta = []
    for m in metas:
        cm = {}
        for k, v in m.items():
            if v is None: cm[k] = ""
            elif isinstance(v, (list, dict)): cm[k] = json.dumps(v)
            else: cm[k] = v
        clean_meta.append(cm)
    col.add(documents=chunks, embeddings=vecs, metadatas=clean_meta, ids=ids)
    print(f"  flushed {len(chunks)} chunks to external_wikipedia")


if __name__ == "__main__":
    crawl()