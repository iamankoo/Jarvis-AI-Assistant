import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from rapidfuzz import process, fuzz

@dataclass
class LanguageResult:
    language: str
    confidence: float
    script: str
    original_text: str
    normalized_text: str
    action: str | None = None
    target: str | None = None


# Initial corpus mapping Romanized Hindi/Hinglish to English semantics.
# Key: Hinglish variant, Value: Semantic English intent
HINGLISH_SEED_CORPUS = {
    "yaar": "friend",
    "bhai": "brother",
    "kar": "do",
    "karo": "do it",
    "khol": "open",
    "band kar": "close",
    "chalu kar": "start",
    "rok": "stop",
    "zyada": "increase",
    "kam": "decrease",
    "aage": "next",
    "peeche": "previous",
    "theek": "okay",
    "haan": "yes",
    "nahi": "no",
    "kya": "what",
    "de": "give",
    "le": "take",
    "sun": "listen",
    "bol": "say",
    "dikh": "show",
    "likh": "write",
    "padh": "read",
    "bhej": "send",
    "band": "off",
    "on kar": "turn on",
    "off kar": "turn off",
    "volume badhao": "increase volume",
    "volume ghataao": "decrease volume",
    "screenshot le": "take screenshot",
    "file khol": "open file",
    "browser khol": "open browser",
    "music chala": "play music",
    "music band kar": "stop music",
    "next song": "next track",
    "shutdown kar": "shutdown"
}


class MultilingualEngine:
    def __init__(self, db_path: str | Path = "data/memory/multilingual_corpus.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.corpus = HINGLISH_SEED_CORPUS.copy()
        
        self._init_db()
        self._load_personal_corpus()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS learned_corrections (
                    original_word TEXT PRIMARY KEY,
                    corrected_word TEXT,
                    semantic_intent TEXT,
                    frequency INTEGER DEFAULT 1,
                    last_used TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def _load_personal_corpus(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT original_word, semantic_intent FROM learned_corrections")
            for row in cursor.fetchall():
                # Personal corpus overwrites seed corpus
                self.corpus[row[0]] = row[1]

    def learn_correction(self, original: str, semantic: str):
        """Learn from user repetition/correction."""
        original = original.lower().strip()
        semantic = semantic.lower().strip()
        
        self.corpus[original] = semantic
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO learned_corrections (original_word, corrected_word, semantic_intent)
                VALUES (?, ?, ?)
                ON CONFLICT(original_word) DO UPDATE SET 
                    semantic_intent = excluded.semantic_intent,
                    frequency = frequency + 1,
                    last_used = CURRENT_TIMESTAMP
            """, (original, semantic, semantic))

    def detect_language(self, text: str) -> tuple[str, str]:
        """Detects language and script. Returns (language, script)."""
        # Devanagari Unicode range: \u0900-\u097F
        if re.search(r'[\u0900-\u097F]', text):
            # If it contains Devanagari and Latin, it's mixed (Hinglish)
            if re.search(r'[A-Za-z]', text):
                return "hinglish", "mixed"
            return "hindi", "devanagari"
            
        # Roman script
        text_lower = text.lower()
        
        # Check against Hinglish corpus using exact match first
        # Sort corpus by length of key (longest first)
        sorted_corpus = sorted(self.corpus.items(), key=lambda item: len(item[0]), reverse=True)
        
        hinglish_words_found = 0
        words = text_lower.split()
        total_words = len(words)
        
        # Check phrase matches first
        temp_text = text_lower
        for trigger, _ in sorted_corpus:
            if len(trigger.split()) > 1:
                if trigger in temp_text:
                    hinglish_words_found += len(trigger.split())
                    temp_text = temp_text.replace(trigger, "")
                    
        # Check remaining single words
        for word in temp_text.split():
            if word in self.corpus:
                hinglish_words_found += 1
                
        # If >= 15% of words are in our Hinglish dictionary, classify as Hinglish
        if total_words > 0 and (hinglish_words_found / total_words) >= 0.15:
            return "hinglish", "latin"
            
        # Otherwise assume English (or unknown romanized)
        return "english", "latin"

    def normalize(self, text: str, language: str) -> str:
        """Applies rapidfuzz transliteration correction and semantic mapping."""
        if language == "english":
            return text
            
        words = text.lower().split()
        normalized_words = []
        
        # Multi-word phrasing is tricky with simple split. 
        # For a robust implementation, we check n-grams starting from longest.
        # But for this prompt's scope, we will do word-by-word with rapidfuzz,
        # and simple phrase replacement first.
        
        # Phrase replacement (e.g. "volume badhao")
        current_text = text.lower()
        # Sort corpus by length of key (longest first) to replace phrases before words
        sorted_corpus = sorted(self.corpus.items(), key=lambda item: len(item[0]), reverse=True)
        
        # We need a copy to avoid infinite loops if replacement contains the trigger
        temp_text = current_text
        for trigger, semantic in sorted_corpus:
            # Word boundary regex to avoid partial matches
            pattern = r'\b' + re.escape(trigger) + r'\b'
            temp_text = re.sub(pattern, semantic, temp_text)
            
        # RapidFuzz for spell variations on remaining words
        # Only if we know it's a single word hinglish fallback
        final_words = []
        for word in temp_text.split():
            # If word is already a known English semantic, keep it
            if word in self.corpus.values():
                final_words.append(word)
                continue
                
            # Try fuzzy matching against keys (lowered cutoff for 4-letter words)
            match = process.extractOne(word, self.corpus.keys(), scorer=fuzz.ratio, score_cutoff=70)
            if match:
                matched_key = match[0]
                final_words.append(self.corpus[matched_key])
            else:
                final_words.append(word)
                
        return " ".join(final_words)

    def extract_command(self, text: str) -> tuple[str | None, str | None]:
        """Simple rule-based action/target extraction."""
        text = text.lower()
        
        # Some basic patterns
        if "open" in text:
            target = text.replace("open", "").replace("app", "").replace("file", "").replace("browser", "").strip()
            return "open_app", target if target else None
            
        if "close" in text or "turn off" in text or "stop" in text:
            target = text.replace("close", "").replace("turn off", "").replace("stop", "").strip()
            return "close_app", target if target else None
            
        if "increase volume" in text or "volume up" in text:
            return "volume_up", None
            
        if "decrease volume" in text or "volume down" in text:
            return "volume_down", None
            
        if "take screenshot" in text or "screenshot" in text:
            return "screenshot", None
            
        if "play music" in text:
            return "play_music", None
            
        if "next track" in text or "next song" in text:
            return "next_track", None
            
        if "shutdown" in text:
            return "shutdown", None
            
        return None, None

    def process(self, text: str) -> LanguageResult:
        language, script = self.detect_language(text)
        
        # Normalize to semantic English for the LLM
        normalized = self.normalize(text, language)
        
        # Extract intent from normalized text
        action, target = self.extract_command(normalized)
        
        # Confidence logic is arbitrary for this implementation without an NLP model
        confidence = 0.95 if action else 0.80
        
        return LanguageResult(
            language=language,
            confidence=confidence,
            script=script,
            original_text=text,
            normalized_text=normalized,
            action=action,
            target=target
        )
