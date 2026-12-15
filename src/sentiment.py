"""Live financial news fetcher and VADER-based market sentiment analyzer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import quote_plus

import feedparser
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

FINANCIAL_LEXICON: dict[str, float] = {
    "bullish": 2.4,
    "bearish": -2.4,
    "outperform": 2.0,
    "underperform": -2.0,
    "upgrade": 2.0,
    "upgrades": 2.0,
    "downgrade": -2.2,
    "downgrades": -2.2,
    "surge": 2.0,
    "surges": 2.0,
    "rally": 1.9,
    "rallies": 1.9,
    "plunge": -2.3,
    "plunges": -2.3,
    "slump": -2.0,
    "slumps": -2.0,
    "breakout": 1.8,
    "buyback": 1.6,
    "dividend": 1.4,
    "beat": 1.5,
    "beats": 1.5,
    "miss": -1.6,
    "misses": -1.6,
    "profit": 1.2,
    "loss": -1.6,
    "losses": -1.8,
    "debt": -0.8,
    "default": -2.5,
    "fraud": -3.0,
    "probe": -1.5,
    "penalty": -1.6,
    "record high": 2.0,
    "all-time high": 2.0,
    "52-week high": 1.8,
    "52-week low": -1.8,
}


@dataclass
class NewsArticle:
    title: str
    publisher: str
    published: str
    link: str
    score: float
    sentiment: str


@dataclass
class SentimentSummary:
    overall_score: float
    label: str
    positive_count: int
    neutral_count: int
    negative_count: int
    articles: list[NewsArticle]


def build_analyzer() -> SentimentIntensityAnalyzer:
    """Create a VADER analyzer augmented with financial market terms."""
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(FINANCIAL_LEXICON)
    return analyzer


def classify_score(score: float) -> str:
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def _fetch_yfinance_news(ticker: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    try:
        raw_news: list[dict[str, Any]] = yf.Ticker(ticker).news or []
    except Exception:
        return items

    for entry in raw_news:
        content = entry.get("content") if isinstance(entry.get("content"), dict) else None
        if content:
            title = content.get("title", "")
            publisher = (content.get("provider") or {}).get("displayName", "Yahoo Finance")
            published = content.get("pubDate", "")[:16].replace("T", " ")
            link = (content.get("canonicalUrl") or {}).get("url", "")
        else:
            title = entry.get("title", "")
            publisher = entry.get("publisher", "Yahoo Finance")
            published = str(entry.get("providerPublishTime", ""))
            link = entry.get("link", "")

        if title:
            items.append(
                {
                    "title": title.strip(),
                    "publisher": publisher,
                    "published": published,
                    "link": link,
                }
            )
    return items


def _fetch_google_news_rss(company_name: str, ticker: str, max_items: int = 12) -> list[dict[str, str]]:
    base_symbol = ticker.split(".")[0]
    clean_company = company_name.replace("(NSE)", "").replace("(BSE)", "").strip()
    query = quote_plus(f"{clean_company} OR {base_symbol} stock NSE BSE")
    url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    items: list[dict[str, str]] = []
    try:
        feed = feedparser.parse(url)
        for entry in feed.entries[:max_items]:
            title = getattr(entry, "title", "").strip()
            if not title:
                continue
            source = getattr(getattr(entry, "source", None), "title", "Google News")
            published = getattr(entry, "published", "")[:22]
            link = getattr(entry, "link", "")
            items.append(
                {
                    "title": title,
                    "publisher": source,
                    "published": published,
                    "link": link,
                }
            )
    except Exception:
        return items
    return items


def analyze_headlines(raw_articles: list[dict[str, str]]) -> SentimentSummary:
    """Score a list of news headline dicts and return an aggregated SentimentSummary."""
    analyzer = build_analyzer()
    seen_titles: set[str] = set()
    scored_articles: list[NewsArticle] = []

    for item in raw_articles:
        title = item.get("title", "").strip()
        norm_key = title.lower()
        if not title or norm_key in seen_titles:
            continue
        seen_titles.add(norm_key)

        score = float(analyzer.polarity_scores(title)["compound"])
        sentiment = classify_score(score)
        scored_articles.append(
            NewsArticle(
                title=title,
                publisher=item.get("publisher", "News"),
                published=item.get("published", ""),
                link=item.get("link", ""),
                score=round(score, 3),
                sentiment=sentiment,
            )
        )

    if not scored_articles:
        return SentimentSummary(
            overall_score=0.0,
            label="Neutral",
            positive_count=0,
            neutral_count=0,
            negative_count=0,
            articles=[],
        )

    scores = [a.score for a in scored_articles]
    overall = round(sum(scores) / len(scores), 3)
    pos_cnt = sum(1 for a in scored_articles if a.sentiment == "Positive")
    neg_cnt = sum(1 for a in scored_articles if a.sentiment == "Negative")
    neu_cnt = sum(1 for a in scored_articles if a.sentiment == "Neutral")

    if overall >= 0.08:
        label = "Bullish"
    elif overall <= -0.08:
        label = "Bearish"
    else:
        label = "Neutral"

    return SentimentSummary(
        overall_score=overall,
        label=label,
        positive_count=pos_cnt,
        neutral_count=neu_cnt,
        negative_count=neg_cnt,
        articles=scored_articles,
    )


def fetch_and_analyze_news(ticker: str, company_name: str = "") -> SentimentSummary:
    """Fetch live news from Yahoo Finance & Google News RSS and score sentiment."""
    combined = _fetch_yfinance_news(ticker) + _fetch_google_news_rss(
        company_name or ticker.split(".")[0], ticker
    )
    return analyze_headlines(combined[:20])
