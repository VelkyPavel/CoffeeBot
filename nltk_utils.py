import nltk
import numpy as np
# Downloading NLTK and bypassing ssl certificate issue on mac
import ssl
ssl._create_default_https_context = ssl._create_unverified_context # If the code signals here issue, than you can delete this line of code, which will probably fix the isssue
nltk.download("punkt_tab") # The tokenizer
# ------------
from nltk.stem.porter import PorterStemmer
stemmer = PorterStemmer()

def tokenize(sentence): # Splits the sentence into chunks of words
    return nltk.word_tokenize(sentence)

def stem(word): # Removes the ending of the word
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, all_words): # A method to turn the words into numbers and holds the XY values
    tokenized_sentence = [stem(word) for word in tokenized_sentence]
    bag = np.zeros(len(all_words), dtype=np.float32) # Creates a list of 0 with len of words
    for index, word in enumerate(all_words): # The XY values
        if word in tokenized_sentence:
            bag[index] = 1.0
    return bag





# debug
'''
a = "Hello, how are you?"
print(a)
a = tokenize(a)
print(a)

words = ["Organize", "organizes", "organizin g"]
print(words)
stemmed_words = [stem(word) for word in words]
print(stemmed_words)

sentence = ["hello", "how", "are", "you"]
words = ["hi", "hello", "I", "you", "bye", "thanks", "cool"]
bog = bag_of_words(sentence, words)
print(bog)
'''