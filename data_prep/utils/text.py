import functools
import re
import string
import unicodedata
from logging import getLogger

from pandas import DataFrame

logger = getLogger()


MANDATORY_CHARS = (
    'abcdefghijklmnopqrstuvwxyz'
    '0123456789'
    'àáâäãåæçèéêëìíîïñòóôöõùúûüýÿ'
    'œ'
    'ابتثجحخدذرزسشصضطظعغفقكلمنهويىة'
    "'-.,"
    ' '
)

def check_character_loss(func):
    @functools.wraps(func)
    def wrapper(text: str, *args, **kwargs):
        original_text = text
        original_allowed_chars = set(c for c in original_text.strip() if c in MANDATORY_CHARS)
        result = func(text, *args, **kwargs)
        cleaned_chars = set(result)
        missing_chars = original_allowed_chars - cleaned_chars
        if missing_chars:
            snippet = original_text.strip().replace("\n", " ")[:100]
            logger.warning(
                f"[{func.__name__}] Character(s) lost during cleaning: {missing_chars} | Original text: \"{snippet}\""
            )
        return result
    return wrapper


@check_character_loss
def map_persian_to_arabic(text: str) -> str:
    """
    Maps Persian and Urdu-specific letters to their closest Arabic equivalents.

    Covers letters used in Persian and Urdu that are not present in standard Arabic.
    Ensures consistency for ASR tasks focused on Arabic script.
    """
    persian_urdu_to_arabic = {
        # Persian/Urdu letters
        'پ': 'ب',  # Peh
        'چ': 'ج',  # Cheh
        'ژ': 'ز',  # Zheh
        'ک': 'ك',  # Persian Kaf
        'گ': 'ك',  # Gaf → Arabic Kaf (closest visual)
        'ی': 'ي',  # Farsi Yeh
        'ے': 'ي',  # Urdu Yeh
        'ۀ': 'ه',  # Heh with Yeh above
        'ہ': 'ه',  # Urdu Heh
        'ھ': 'ه',  # Do Chashmi He
        'ۂ': 'ه',  # Heh goal with hamza
        'ۃ': 'ه',  # Taa marbuta goal

        # Rare and region-specific characters
        'ڤ': 'ف',  # Veh
        'ڨ': 'ق',  # Qaf variant
        'ڥ': 'ف',  # Farsi Feh variant
        'ٹ': 'ت',  # Tteh → Teh
        'ڈ': 'د',  # Ddal → Dal
        'ڑ': 'ر',  # Rreh → Reh
        'ں': 'ن',  # Noon Ghunna → Noon
        'ۓ': 'ي',  # Yeh barree
        'ۓ': 'ي',  # Yeh with small v

        # Urdu diacritics / optional
        'ْ': '',   # Sukoon (already removed by diacritic stripper)
        'ٌ': '',   # Tanwin (if not already stripped)
        'ّ': '',   # Shadda (if not already stripped)

        # Arabic presentation forms (in case Unicode normalization fails to catch them)
        'ﺍ': 'ا', 'ﺏ': 'ب', 'ﺕ': 'ت', 'ﺙ': 'ث', 'ﺝ': 'ج',
        'ﺡ': 'ح', 'ﺥ': 'خ', 'ﺩ': 'د', 'ﺫ': 'ذ', 'ﺭ': 'ر',
        'ﺯ': 'ز', 'ﺱ': 'س', 'ﺵ': 'ش', 'ﺹ': 'ص', 'ﺽ': 'ض',
        'ﻁ': 'ط', 'ﻅ': 'ظ', 'ﻉ': 'ع', 'ﻍ': 'غ', 'ﻑ': 'ف',
        'ﻕ': 'ق', 'ﻙ': 'ك', 'ﻝ': 'ل', 'ﻡ': 'م', 'ﻥ': 'ن',
        'ﻩ': 'ه', 'ﻭ': 'و', 'ﻱ': 'ي',
    }

    for non_arabic, arabic_equiv in persian_urdu_to_arabic.items():
        text = text.replace(non_arabic, arabic_equiv)
    return text


def is_arabic(char: str) -> bool:
    """Returns True if the character is an Arabic character."""
    return '\u0600' <= char <= '\u06FF' or '\u0750' <= char <= '\u077F' or \
           '\u08A0' <= char <= '\u08FF' or '\uFB50' <= char <= '\uFDFF' or \
           '\uFE70' <= char <= '\uFEFF' or '\U00010E60' <= char <= '\U00010E7F'

@check_character_loss
def remove_diacritics(text: str) -> str:
    """
    Removes Arabic diacritics (tashkeel) from the given text,
    while preserving non-Arabic diacritics (e.g., French accents).

    Args:
        text (str): Text with possible diacritics.

    Returns:
        str: Text with only Arabic diacritics removed.
    """
    decomposed = unicodedata.normalize('NFD', text)
    result = []

    last_base = None
    for char in decomposed:
        if unicodedata.category(char) != 'Mn':
            result.append(char)
            last_base = char
        else:
            # Remove diacritic only if last base character is Arabic
            if last_base and is_arabic(last_base):
                continue  # skip Arabic diacritic
            else:
                result.append(char)  # keep French-style diacritic

    return unicodedata.normalize('NFC', ''.join(result))  # Re-compose for clean output

@check_character_loss
def normalize_numbers_to_arabic(text: str) -> str:
    """
    Converts all numbers to Arabic numerals (0-9).

    This function normalizes various numeral systems to standard
    Arabic numerals, including Arabic-Indic digits and Persian digits.

    Args:
        text (str): Text containing numbers in various numeral systems.

    Returns:
        str: Text with all numbers converted to Arabic numerals (0-9).
    """
    arabic_indic_to_arabic = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')
    persian_to_arabic = str.maketrans('۰۱۲۳۴۵۶۷۸۹', '0123456789')
    text = text.translate(arabic_indic_to_arabic)
    text = text.translate(persian_to_arabic)
    return text

@check_character_loss
def remove_emojis(text: str) -> str:
    """
    Removes all emojis from the input text.

    This function uses comprehensive Unicode ranges to detect and remove
    all types of emojis, including emoticons, symbols, pictographs,
    transport symbols, and flags.

    Args:
        text (str): Text containing emojis to be removed.

    Returns:
        str: Text with all emojis removed.
    """
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F700-\U0001F77F"  # alchemical symbols
        "\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
        "\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
        "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
        "\U0001FA00-\U0001FA6F"  # Chess Symbols
        "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
        "\U0001F1E0-\U0001F1FF"  # flags (iOS)
        "\U00002702-\U000027B0"  # dingbats
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub(r'', text)

@check_character_loss
def remove_punctuation(text: str) -> str:
    """
    Removes all punctuation characters from the input text,
    except for specific characters that are preserved for linguistic reasons.

    Preserves:
    - Apostrophes (') for contractions
    - Hyphens (-) for compound words
    - Periods (.) for abbreviations and decimals
    - Commas (,) for number formatting

    Args:
        text (str): Text containing punctuation to be removed.

    Returns:
        str: Text with most punctuation removed, except for preserved characters.
    """
    # Characters to preserve for linguistic/formatting reasons
    preserved_chars = "'-.,"
    
    # Arabic punctuation and extra symbols
    arabic_punct = "؟،؛ـ«»\""
    additional_punct = "—–•·×⁄°′″†‚„€$£¥¢§¶©®™+*!?<>[]()_=\\|^`~"
    
    # Get standard ASCII punctuation minus preserved ones
    english_punct = ''.join(c for c in string.punctuation if c not in preserved_chars)
    
    # Combine and deduplicate all punctuation to remove
    all_punct_to_remove = ''.join(set(english_punct + arabic_punct + additional_punct))
    
    # Build translation table and remove
    translator = str.maketrans('', '', all_punct_to_remove)
    return text.translate(translator)


@check_character_loss
def keep_only_target_languages(text: str) -> str:
    """
    Filters text to keep only lowercase French, English, and Arabic characters.

    This function uses a whitelist approach to retain only characters
    from the target languages, including accented French characters
    and Arabic script, while removing all other scripts and symbols.

    Args:
        text (str): Text containing mixed language characters.

    Returns:
        str: Text containing only French, English, Arabic characters and spaces.
    """
    allowed_chars = (
        'abcdefghijklmnopqrstuvwxyz'
        '0123456789'
        'àáâäãåæçèéêëìíîïñòóôöõùúûüýÿ'  # Common French accented characters
        'œ'  # French ligature
        'ابتثجحخدذرزسشصضطظعغفقكلمنهويءآأإؤئىة'  # Arabic letters
        "'-.," # Apostrophe for contractions
        ' '  # Space
    )
    return ''.join(char for char in text if char in allowed_chars)

@check_character_loss
def normalize_whitespace(text: str) -> str:
    """
    Normalizes whitespace characters in the input text.

    This function replaces multiple consecutive whitespace characters
    with single spaces and removes leading and trailing whitespace
    to ensure consistent formatting.

    Args:
        text (str): Text with irregular whitespace formatting.

    Returns:
        str: Text with normalized whitespace formatting.
    """
    text = re.sub(r'\s+', ' ', text)
    text = text.replace('\xa0', ' ')
    return text.strip()

def remove_arabic_presentation_forms(text: str) -> str:
    """
    Removes Arabic presentation forms (e.g. ligatures like 'ﻤ') which are
    deprecated and non-standard in modern Unicode.
    
    Returns normalized base characters.
    """
    return unicodedata.normalize("NFKC", text)

def clean_text(text: str) -> str:
  text = normalize_whitespace(text)
  text = remove_punctuation(text)
  text = remove_emojis(text)
  text = text.lower()
  text = map_persian_to_arabic(text)
  text = remove_arabic_presentation_forms(text)
  text = remove_diacritics(text)
  text = normalize_numbers_to_arabic(text)
  # Filter by target languages first to avoid processing unwanted characters
  text = keep_only_target_languages(text)
  return text


def clean_dataframe_text_column(df: DataFrame, text_column: str = "transcript") -> DataFrame:
    """
    Cleans text data in a specified column of a DataFrame.

    Applies comprehensive text cleaning to the specified column,
    including Persian character mapping, lowercasing, diacritic removal,
    number normalization, emoji removal, punctuation removal,
    and language filtering.

    Args:
        df (DataFrame): The pandas DataFrame containing the text data.
        text_column (str): Name of the column to clean. Defaults to "transcript".

    Returns:
        DataFrame: DataFrame with the specified column cleaned.
    """
    df[text_column] = df[text_column].astype(str).apply(clean_text)
    return df

def _test_cleaning():
    """
    Test function that runs `clean_text` on a string with edge cases
    and prints the cleaned result.
    """
    test_string = """
    🧠 123٤٥۶۷٨٩٠! هذا نَصٌّ بِالتَّشْكِيلْ، مع بعض الرموز مثل ؟،؛ والرموز اللاتينية: à, é, ç, œ.
    Here's a mix: پ، چ، گ، ژ، ی، ڤ، ٹ، ے، ڥ، ݨ، ۓ – and even deprecated: ﻜﻠﻤﺔ!
    Some Japanese: 日本語, Korean: 한글, Chinese: 中文, Greek: Ελληνικά.
    💡 Also symbols like ™, ©, €, 🐍 and 🤖 plus → ← ↑ ↓ arrows and 🇺🇸 flags.
    White space   non-breaking spaces and		tabs, \n newlines, \r carriage returns.
    Fractions: ½ ¼, superscripts: ⁰ ¹ ² ³, and currency symbols: $ ¥ £ ₹.
    """
    cleaned = clean_text(test_string)
    print("Original text:\n", test_string)
    print("\nCleaned text:\n", cleaned)

    original_set = set(test_string)
    cleaned_set = set(cleaned)
    removed_chars = sorted(original_set - cleaned_set)
    print("Removed characters:", removed_chars)


if __name__ == "__main__":
    _test_cleaning()

 