# app/utils/predictor.py
import nltk
from nltk.corpus import words
import difflib

# Ensure NLTK data is downloaded
try:
    nltk.data.find("corpora/words")
except LookupError:
    print("Downloading NLTK words corpus...")
    nltk.download("words", quiet=True)

class WordPredictor:
    def __init__(self):
        """Initialize with NLTK word list"""
        self.word_list = [w.upper() for w in words.words()]  # Convert to uppercase for consistency
        self.common_words = [
            "THE", "BE", "TO", "OF", "AND", "A", "IN", "THAT", "HAVE", "I",
            "IT", "FOR", "NOT", "ON", "WITH", "HE", "AS", "YOU", "DO", "AT",
            "THIS", "BUT", "HIS", "BY", "FROM", "THEY", "WE", "SAY", "HER", "SHE",
            "OR", "AN", "WILL", "MY", "ONE", "ALL", "WOULD", "THERE", "THEIR",
            "WHAT", "SO", "UP", "OUT", "IF", "ABOUT", "WHO", "GET", "WHICH", "GO",
            "ME", "WHEN", "MAKE", "CAN", "LIKE", "TIME", "NO", "JUST", "HIM", "KNOW",
            "TAKE", "PEOPLE", "INTO", "YEAR", "YOUR", "GOOD", "SOME", "COULD", "THEM",
            "SEE", "OTHER", "THAN", "THEN", "NOW", "LOOK", "ONLY", "COME", "ITS", "OVER"
        ]
        print(f"✓ Word predictor initialized with {len(self.word_list)} words")
    
    def predict(self, text_so_far, top_n=5):
        """
        Predict next word based on current text
        
        Args:
            text_so_far: Current decoded text
            top_n: Number of suggestions to return
            
        Returns:
            List of suggested words
        """
        if not text_so_far or not text_so_far.strip():
            # If no text, return common words
            return self.common_words[:top_n]
        
        words_list = text_so_far.strip().split()
        if not words_list:
            return self.common_words[:top_n]
        
        last_word = words_list[-1].upper()
        
        # If last word is very short, prioritize prefix matches
        if len(last_word) <= 2:
            suggestions = [w for w in self.word_list if w.startswith(last_word)]
            # Add common words that start with this prefix
            common_matches = [w for w in self.common_words if w.startswith(last_word)]
            suggestions = list(dict.fromkeys(common_matches + suggestions))  # Remove duplicates, keep order
        else:
            # For longer words, use fuzzy matching
            suggestions = difflib.get_close_matches(
                last_word, 
                self.word_list, 
                n=top_n * 2,  # Get more candidates
                cutoff=0.6
            )
            
            # Prioritize exact prefix matches
            prefix_matches = [w for w in self.word_list if w.startswith(last_word)]
            suggestions = list(dict.fromkeys(prefix_matches + suggestions))
        
        return suggestions[:top_n]
    
    def autocorrect(self, word, threshold=0.8):
        """
        Autocorrect a single word
        
        Args:
            word: Word to correct
            threshold: Minimum similarity score (0-1)
            
        Returns:
            Corrected word or original if no good match
        """
        if not word:
            return word
        
        word_upper = word.upper()
        
        # If word exists, return it
        if word_upper in self.word_list:
            return word_upper
        
        # Try to find close match
        matches = difflib.get_close_matches(word_upper, self.word_list, n=1, cutoff=threshold)
        
        return matches[0] if matches else word_upper