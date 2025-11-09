import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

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
keyboard_neighbors = {
    "a": ["q", "w", "s", "z"],
    "b": ["v", "g", "h", "n"],
    "c": ["x", "d", "f", "v"],
    "d": ["s", "e", "r", "f", "c", "x"],
    "e": ["w", "s", "d", "r"],
    "f": ["d", "r", "t", "g", "v", "c"],
    "g": ["f", "t", "y", "h", "b", "v"],
    "h": ["g", "y", "u", "j", "n", "b"],
    "i": ["u", "j", "k", "o"],
    "j": ["h", "u", "i", "k", "n", "m"],
    "k": ["j", "i", "o", "l", "m"],
    "l": ["k", "o", "p"],
    "m": ["n", "j", "k"],
    "n": ["b", "h", "j", "m"],
    "o": ["i", "k", "l", "p"],
    "p": ["o", "l"],
    "q": ["w", "a"],
    "r": ["e", "d", "f", "t"],
    "s": ["a", "w", "e", "d", "x", "z"],
    "t": ["r", "f", "g", "y"],
    "u": ["y", "h", "j", "i"],
    "v": ["c", "f", "g", "b"],
    "w": ["q", "a", "s", "e"],
    "x": ["z", "s", "d", "c"],
    "y": ["t", "g", "h", "u"],
    "z": ["a", "s", "x"],
}

def add_typos(word, typo_prob=0):
    chars = list(word)
    for i, c in enumerate(chars):
        if c.lower() in keyboard_neighbors and random.random() < typo_prob:
            chars[i] = random.choice(keyboard_neighbors[c.lower()])
    return "".join(chars)

def replace_synonym(word, synonym_prob=0.2):
    # Decide randomly whether to replace this word
    if random.random() < synonym_prob:
        # Get all synsets (all possible meanings) of the word
        synsets = wordnet.synsets(word)
        if synsets:
            # Pick a random synset (random meaning)
            synset = random.choice(synsets)
            # Get all lemmas (synonyms) for that synset
            lemmas = synset.lemmas()
            if lemmas:
                # Pick a random lemma (synonym) that is not the same as the original word
                candidate_lemmas = [lemma.name() for lemma in lemmas if lemma.name().lower() != word.lower()]
                if candidate_lemmas:
                    # Replace underscores with spaces for multi-word synonyms
                    synonym = random.choice(candidate_lemmas).replace("_", " ")
                    return synonym
    # If no synonym replacement happened, return the original word
    return word

def custom_transform(example):
    text = example["text"].lower()
    words = text.split()
    transformed_words = []
    for word in words:
        word = replace_synonym(word, synonym_prob=0.5)  # synonym replacement
        word = add_typos(word, typo_prob=0.005)           # inject typos
        transformed_words.append(word)
    example["text"] = " ".join(transformed_words)
    return example
