detokenizer = TreebankWordDetokenizer()

CONTRACTION_RULES = [
    (r"\bis not\b", "isn't"),
    (r"\bare not\b", "aren't"),
    (r"\bwas not\b", "wasn't"),
    (r"\bwere not\b", "weren't"),
    (r"\bdo not\b", "don't"),
    (r"\bdoes not\b", "doesn't"),
    (r"\bdid not\b", "didn't"),
    (r"\bcannot\b", "can't"),
    (r"\bcan not\b", "can't"),
    (r"\bwill not\b", "won't"),
    (r"\bi am\b", "i'm"),
    (r"\bit is\b", "it's"),
    (r"\bhe is\b", "he's"),
    (r"\bshe is\b", "she's"),
    (r"\bthey are\b", "they're"),
    (r"\bwe are\b", "we're"),
    (r"\byou are\b", "you're"),
]

LEXICAL_SWAP = {
    "movie": "film",
    "film": "movie",
    "kids": "children",
    "children": "kids",
    "buy": "purchase",
    "purchase": "buy",
    "help": "assist",
    "assist": "help",
    "start": "begin",
    "begin": "start",
    "end": "finish",
    "finish": "end",
    "big": "large",
    "large": "big",
    "small": "little",
    "little": "small",
}

def preserve_case(src: str, tgt: str) -> str:
    if src.isupper():
        return tgt.upper()
    if src[:1].isupper():
        return tgt.capitalize()
    return tgt

def apply_contraction_rules(text: str, prob: float = 0.5) -> str:
    out = text
    for pattern, replacement in CONTRACTION_RULES:
        if random.random() < prob:
            out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    return out

def lexical_swap_rule(text: str, prob: float = 0.2) -> str:
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)

    for i, (tok, tag) in enumerate(tagged):
        low = tok.lower()

        # меняем только alphabetic токены
        if not tok.isalpha():
            continue

        # простая защита: не трогаем proper nouns
        if tag in {"NNP", "NNPS"}:
            continue

        if low in LEXICAL_SWAP and random.random() < prob:
            tokens[i] = preserve_case(tok, LEXICAL_SWAP[low])

    return detokenizer.detokenize(tokens)

def simple_negation_normalization(text: str, prob: float = 0.3) -> str:
    # обратное разворачивание contractions -> full form
    reverse_rules = [
        (r"\bisn't\b", "is not"),
        (r"\baren't\b", "are not"),
        (r"\bwasn't\b", "was not"),
        (r"\bweren't\b", "were not"),
        (r"\bdon't\b", "do not"),
        (r"\bdoesn't\b", "does not"),
        (r"\bdidn't\b", "did not"),
        (r"\bcan't\b", "cannot"),
        (r"\bwon't\b", "will not"),
        (r"\bi'm\b", "i am"),
        (r"\bit's\b", "it is"),
        (r"\bhe's\b", "he is"),
        (r"\bshe's\b", "she is"),
        (r"\bthey're\b", "they are"),
        (r"\bwe're\b", "we are"),
        (r"\byou're\b", "you are"),
    ]

    out = text
    for pattern, replacement in reverse_rules:
        if random.random() < prob:
            out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    return out

def cleanup_spaces(text: str) -> str:
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()

def rule_based_transform(text: str) -> str:
    # случайно выбираем 1-2 типа трансформаций
    transforms = [
        lambda x: apply_contraction_rules(x, prob=0.7),
        lambda x: lexical_swap_rule(x, prob=0.25),
        lambda x: simple_negation_normalization(x, prob=0.3),
    ]

    n_ops = random.choice([1, 2])
    chosen = random.sample(transforms, k=n_ops)

    out = text
    for fn in chosen:
        out = fn(out)

    out = cleanup_spaces(out)
    return out

def custom_transform(example):
    ex = example["text"]
    ex = rule_based_transform(ex)
    example["text"] = ex
    return example