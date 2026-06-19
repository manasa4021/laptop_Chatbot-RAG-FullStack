import time
import aiohttp
import asyncio
import re
import nltk
nltk.download('wordnet')
from typing import List, Dict
from nltk.corpus import wordnet as wn


# -----------------------------------------------------
# Simple TTL Cache
# -----------------------------------------------------
class TTLCache:
    def __init__(self, ttl_seconds=3600):
        self.ttl = ttl_seconds
        self.cache = {}

    def get(self, key: str):
        entry = self.cache.get(key)
        if not entry:
            return None
        value, timestamp = entry
        if time.time() - timestamp > self.ttl:
            del self.cache[key]
            return None
        return value

    def set(self, key: str, value):
        self.cache[key] = (value, time.time())


# -----------------------------------------------------
# Main Hybrid YouTube Recommender
# -----------------------------------------------------
class HybridYouTubeRecommender:
    INVIDIOUS_INSTANCES = [
        "https://yewtu.be",
        "https://iv.melmac.space",
        "https://invidious.privacydev.net",
        "https://vid.puffyan.us"
    ]

    def __init__(self):
        self.cache = TTLCache(ttl_seconds=7200)  # 2 hours

    # -------------------------------------------------
    # Extract meaningful words
    # -------------------------------------------------
    def extract_keywords(self, text: str) -> List[str]:
        words = re.findall(r"[a-zA-Z]+", text.lower())
        return [w for w in words if len(w) > 3]

    # -------------------------------------------------
    # Dynamic synonym + lemma expansion using WordNet
    # -------------------------------------------------
    def expand_synonyms(self, word: str) -> List[str]:
        synonyms = set()
        word = word.lower()
        synonyms.add(word)

        # Restrict to FIRST synset for relevance
        synsets = wn.synsets(word)
        if not synsets:
            return [word]

        for lemma in synsets[0].lemmas():
            synonyms.add(lemma.name().replace("_", " ").lower())

        # Add stems
        if word.endswith("ing"):
            synonyms.add(word[:-3])
        if word.endswith("ed"):
            synonyms.add(word[:-2])
        if word.endswith("er"):
            synonyms.add(word[:-2])

        return list(synonyms)

    # -------------------------------------------------
    # Build multi-query search phrases
    # -------------------------------------------------
    def build_queries(self, product: str, user_query: str) -> List[str]:
        keywords = self.extract_keywords(user_query)

        # Expand synonyms
        expanded_terms = []
        for k in keywords:
            expanded_terms.extend(self.expand_synonyms(k))

        expanded_terms = list(set(expanded_terms))

        # If we got nothing
        if not expanded_terms:
            expanded_terms = keywords

        search_phrases = []
        for term in expanded_terms:
            search_phrases.append(f"{product} {term} fix")
            search_phrases.append(f"{product} {term} troubleshooting")
            search_phrases.append(f"{product} {term} repair")
            search_phrases.append(f"{product} {term} problem")
            search_phrases.append(f"{product} {term} issue")

        # LIMIT the number of queries → avoids noise + wrong videos
        return list(set(search_phrases))[:15]

    # -------------------------------------------------
    # Async search for a single query on a single instance
    # -------------------------------------------------
    async def _search_single(self, session, instance: str, query: str):
        try:
            url = f"{instance}/api/v1/search"
            async with session.get(
                url,
                params={"q": query, "type": "video", "sort": "relevance"},
                timeout=10
            ) as resp:
                if resp.status != 200:
                    return []

                data = await resp.json()

                results = []
                for item in data[:3]:
                    results.append({
                        "video_id": item.get("videoId"),
                        "title": item.get("title", ""),
                        "url": f"https://www.youtube.com/watch?v={item.get('videoId')}",
                        "channel": item.get("author", ""),
                        "views": int(item.get("viewCount", 0)),
                        "duration": int(item.get("lengthSeconds", 0)),
                        "thumbnail": item.get("videoThumbnails", [{}])[0].get("url", "")
                    })

                return results
        except Exception:
            return []

    # -------------------------------------------------
    # Scoring function (improved)
    # -------------------------------------------------
    def score_video(self, video: Dict, keywords: List[str], product_terms: List[str]) -> float:
        score = 0.0
        title = video["title"].lower()
        title_tokens = re.findall(r"[a-zA-Z]+", title)

        # Keyword match (strong indicator)
        for kw in keywords:
            if kw in title_tokens:
                score += 2.0

        # Product match (very strong indicator)
        for pt in product_terms:
            if pt in title_tokens:
                score += 3.0

        # Popularity boost
        score += min(video["views"] / 1_500_000, 2.0)

        # Spam / short video penalty
        if video["duration"] < 30:
            score -= 1.5

        return score

    # -------------------------------------------------
    # Main Async Recommender (cached)
    # -------------------------------------------------
    async def recommend_async(
        self,
        product: str,
        user_query: str,
        max_results: int = 3
    ) -> List[Dict]:

        cache_key = f"{product}|{user_query}"
        cached = self.cache.get(cache_key)
        if cached:
            return cached

        queries = self.build_queries(product, user_query)

        # Collect all responses
        all_videos = []

        async with aiohttp.ClientSession() as session:
            tasks = []
            for q in queries:
                for inst in self.INVIDIOUS_INSTANCES:
                    tasks.append(self._search_single(session, inst, q))

            results = await asyncio.gather(*tasks)

        for arr in results:
            all_videos.extend(arr)

        # Dedupe by video ID
        deduped = {}
        for vid in all_videos:
            deduped[vid["video_id"]] = vid

        final_list = list(deduped.values())

        # Build expanded keywords for reranking
        expanded_keywords = []
        for k in self.extract_keywords(user_query):
            expanded_keywords.extend(self.expand_synonyms(k))

        expanded_keywords = list(set(expanded_keywords))

        product_terms = self.extract_keywords(product)

        # Rank items
        final_list.sort(
            key=lambda v: self.score_video(v, expanded_keywords, product_terms),
            reverse=True
        )

        final_list = final_list[:max_results]

        self.cache.set(cache_key, final_list)
        return final_list








