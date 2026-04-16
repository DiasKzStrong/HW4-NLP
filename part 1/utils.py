import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
import re
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet,stopwords 
from nltk import word_tokenize, pos_tag
import nltk
from nltk.tokenize.treebank import TreebankWordDetokenizer
import string


random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.

nltk.download("wordnet")
nltk.download("punkt")
nltk.download("averaged_perceptron_tagger")
nltk.download("stopwords")
nltk.download("punkt_tab")
nltk.download('averaged_perceptron_tagger_eng')


detokenizer = TreebankWordDetokenizer()
STOPWORDS = set(stopwords.words("english"))

COMMON_MISSPELLINGS = {
    "across": "acrosss",
    "because": "becuase",
    "beautiful": "beautifl",
    "boring": "borng",
    "excellent": "excelent",
    "favorite": "favourite",
    "frustrating": "frustratng",
    "funny": "funy",
    "great": "gr8",
    "hated": "hatd",
    "horrible": "horrble",
    "love": "luv",
    "loved": "luvd",
    "perfect": "perfct",
    "terrible": "terrble",
    "wonderful": "wonderfl",
    "amazing": "amazng",
    "awesome": "awsm",
    "bad": "baad",
    "good": "gud",
    "movie": "moive",
    "really": "realy",
}

INTENSIFIERS = {
    "very", "really", "so", "totally", "absolutely",
    "extremely", "quite", "truly", "wonderfully", "highly"
}

def clean_html(text):
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    elif treebank_tag.startswith("V"):
        return wordnet.VERB
    elif treebank_tag.startswith("N"):
        return wordnet.NOUN
    elif treebank_tag.startswith("R"):
        return wordnet.ADV
    return None

def preserve_case(src, tgt):
    if src.isupper():
        return tgt.upper()
    if src[:1].isupper():
        return tgt.capitalize()
    return tgt

def is_content_word(tok, tag):
    return (
        tok.isalpha()
        and tok.lower() not in STOPWORDS
        and len(tok) > 3
        and get_wordnet_pos(tag) is not None
    )

def get_synonyms(word, wn_pos):
    syns = set()
    for syn in wordnet.synsets(word, pos=wn_pos):
        for lemma in syn.lemmas():
            name = lemma.name().replace("_", " ")
            if " " in name:
                continue
            if not name.isalpha():
                continue
            if name.lower() == word.lower():
                continue
            syns.add(name)
    return list(syns)

def choose_reasonable_synonym(word, tag):
    wn_pos = get_wordnet_pos(tag)
    if wn_pos is None:
        return word
    syns = get_synonyms(word.lower(), wn_pos)
    if not syns:
        return word

    syns = sorted(syns, key=lambda s: (abs(len(s) - len(word)), s))
    top_k = syns[:min(3, len(syns))]
    return preserve_case(word, random.choice(top_k))

def synonym_replacement(tokens, tags, alpha=0.22):
    new_tokens = tokens[:]
    candidate_ids = [
        i for i, (tok, tag) in enumerate(zip(tokens, tags))
        if is_content_word(tok, tag) and get_wordnet_pos(tag) in {wordnet.ADJ, wordnet.VERB, wordnet.ADV}
    ]
    if not candidate_ids:
        return new_tokens

    n_replace = max(1, int(alpha * len(candidate_ids)))
    chosen = random.sample(candidate_ids, min(n_replace, len(candidate_ids)))

    for i in chosen:
        repl = choose_reasonable_synonym(tokens[i], tags[i])
        new_tokens[i] = repl

    return new_tokens

def typo_substitution(tokens, p=0.12):
    new_tokens = []
    for tok in tokens:
        low = tok.lower()
        if low in COMMON_MISSPELLINGS and random.random() < p:
            new_tokens.append(preserve_case(tok, COMMON_MISSPELLINGS[low]))
        else:
            new_tokens.append(tok)
    return new_tokens

def delete_intensifiers(tokens, p=0.5):
    out = []
    for tok in tokens:
        if tok.lower() in INTENSIFIERS and random.random() < p:
            continue
        out.append(tok)
    return out

def swap_nearby_stopwords(tokens, p=0.08):
    new_tokens = tokens[:]
    for i in range(len(new_tokens) - 1):
        if (
            new_tokens[i].lower() in STOPWORDS
            and new_tokens[i + 1].lower() in STOPWORDS
            and random.random() < p
        ):
            new_tokens[i], new_tokens[i + 1] = new_tokens[i + 1], new_tokens[i]
    return new_tokens

def cleanup(text):
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()

def custom_transform(example):
    text = clean_html(example["text"])

    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    tags = [tag for _, tag in tagged]

    tokens = synonym_replacement(tokens, tags, alpha=0.85)
    tokens = typo_substitution(tokens, p=0.35)
    tokens = delete_intensifiers(tokens, p=0.80)
    tokens = swap_nearby_stopwords(tokens, p=0.20)

    text = detokenizer.detokenize(tokens)
    text = cleanup(text)

    example["text"] = text
    return example


