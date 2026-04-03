# app/utils/morse_utils.py
class MorseDecoder:
    MORSE_CODE_DICT = {
        ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E",
        "..-.": "F", "--.": "G", "....": "H", "..": "I", ".---": "J",
        "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O",
        ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T",
        "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y",
        "--..": "Z",
        "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
        ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9"
    }

    def __init__(self):
        self.current_symbol = ""      # stores ongoing dots/dashes
        self.decoded_message = ""     # stores full decoded text

    def add_symbol(self, symbol):
        """Add a dot or dash to the current Morse symbol."""
        self.current_symbol += symbol
        if len(self.current_symbol) > 5:  # safety check (max Morse length = 5)
            self.current_symbol = ""

    def end_letter(self):
        """End current symbol and convert it to a letter."""
        if self.current_symbol in self.MORSE_CODE_DICT:
            self.decoded_message += self.MORSE_CODE_DICT[self.current_symbol]
        self.current_symbol = ""

    def decode(self):
        """
        Wrapper version of end_letter() that returns the decoded letter.
        Keeps compatibility with main.py calls.
        """
        if self.current_symbol in self.MORSE_CODE_DICT:
            letter = self.MORSE_CODE_DICT[self.current_symbol]
            self.decoded_message += letter
            self.current_symbol = ""
            return letter
        self.current_symbol = ""
        return ""

    def backspace(self):
        """Remove the last character from the decoded message."""
        self.decoded_message = self.decoded_message[:-1]

    def get_message(self):
        """Return the full decoded message so far."""
        return self.decoded_message

    def set_message(self, new_msg):
        """Manually set the decoded message (overwrite)."""
        self.decoded_message = new_msg