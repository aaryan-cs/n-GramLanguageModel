import nltk
# from nltk.corpus import gutenberg
from collections import defaultdict, Counter
from nltk.util import ngrams
import random
# nltk.download('gutenberg', quiet=True)
# nltk.download('webtext', quiet=True)
N = 5
#I have also included the txt files for harry potter, robert frost in the repository
# emma_words = [w.lower() for w in gutenberg.words('austen-emma.txt')]
with open('sherlock.txt', 'r', encoding='utf-8') as f:
    sherlock_raw = f.read()
sherlock_tokens  = nltk.word_tokenize(sherlock_raw)
sherlock_words = [word.lower() for word in sherlock_tokens if word.isalpha()]


# emma_ngrams =  ngrams(emma_words,N,pad_left = True,pad_right = True,left_pad_symbol = '<s>',right_pad_symbol = '</s>')
sherlock_ngrams = ngrams(sherlock_words,N)

model = defaultdict(Counter)

for ngram in sherlock_ngrams:
    context  = ngram[:-1]
    target = ngram[-1]
    model[context][target] +=1

def generate_text(seed_string, words_to_generate):
    seed_tokens = nltk.word_tokenize(seed_string.lower())
    if len(seed_tokens) < N-1:
        return f"Error: Please enter at least {N-1} words."
    output_sentence = list(seed_tokens)
    history = tuple(seed_tokens[-(N-1):])
    for _ in range(words_to_generate):
        if history not in model:
            break
        possible_continuations = model[history]
        next_word = random.choices(
            list(possible_continuations.keys()), 
            weights=list(possible_continuations.values())
        )[0]
        if next_word == '</s>':
            break
        output_sentence.append(next_word)
        history = tuple(output_sentence[-(N-1):])
    return " ".join(output_sentence)

if __name__ == "__main__":
    while True:
        try:
            user_start = input("\nEnter starting sentence: ")
            count_input = input("How many words to add? ")
            if not count_input.isdigit():
                print("Please enter a valid integer.")
                continue
            num_words = int(count_input)
            result = generate_text(user_start, num_words)
            print(f"\nResult: \"{result}\"")
            
        except KeyboardInterrupt:
            print("\nExiting")
            break
        except Exception as e:
            print(f"An error occurred: {e}")