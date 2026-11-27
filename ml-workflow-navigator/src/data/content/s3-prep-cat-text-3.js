// Stage 3 — D. Text data: cleaning, tokenization, normalisation and representations.
export default {
  's3-text': {
    summary: 'Clean and normalise raw text, then turn it into numbers (counts, TF-IDF or embeddings) that a model can learn from.',
    simple: 'Reviews, support tickets, product titles and chat messages are text, and models need numbers. Text preprocessing cleans the noise (HTML, URLs, odd casing), splits text into tokens (words or pieces of words), and then represents each document as a vector — from simple word counts to learned embeddings that capture meaning.',
    why: 'Raw text is messy and enormous: the same idea appears with different spellings, cases and word forms, and a vocabulary can run into hundreds of thousands of words. Good preprocessing shrinks this noise so the signal stands out, and the right representation decides how much meaning the model can see — word counts know nothing about synonyms, while embeddings do.',
    how: [
      'Clean the text: remove HTML, URLs and junk; normalise whitespace.',
      'Normalise: lowercase, and optionally remove stopwords, stem or lemmatise.',
      'Tokenize into words (or characters / subwords) and add n-grams for short phrases.',
      'Choose a representation: Bag of Words, TF-IDF, or embeddings.',
      'Fit the vectorizer on training data only, inside a Pipeline with the model.',
    ],
    example: 'An Indian e-commerce site wants to route 40,000 customer emails a day into "refund", "delivery", "payment" and "other". Cleaning + TF-IDF + logistic regression reaches 91% accuracy in a day of work — the baseline any fancier approach has to beat.',
    related: ['text-features', 'unstructured-data', 'tf-idf', 'bag-of-words', 'sklearn-pipeline'],
    next: ['text-cleaning', 'dec-text-representation'],
    nextText: 'Start by cleaning the raw text, then decide how to represent it.',
  },

  'dec-text-representation': {
    summary: 'Choose between TF-IDF, Bag of Words, sentence embeddings and transformer models based on goal, data size, compute and the model you plan to use.',
    simple: 'There are several ways to turn text into numbers. Counting words (Bag of Words) or weighting them by how distinctive they are (TF-IDF) is fast and works surprisingly well for classification. Embeddings from pretrained models capture meaning and similarity. Fine-tuned transformers are the most accurate but need deep learning and usually a GPU.',
    why: 'The representation sets the ceiling on what the model can learn. Picking a heavy transformer for a problem TF-IDF solves wastes weeks and money; picking word counts for a problem that hinges on meaning ("cheap" vs "affordable", paraphrases) caps your accuracy. The decision is a trade-off between accuracy, speed, interpretability and infrastructure.',
    how: [
      'Is this a classification task with a few thousand+ labelled examples and you need a strong, fast baseline? → TF-IDF + logistic regression / linear SVM.',
      'Do you plan to use Multinomial Naive Bayes, or need raw counts (e.g. for topic models)? → Bag of Words (CountVectorizer).',
      'Does meaning or similarity matter more than exact words — semantic search, duplicate detection, clustering — or do you have only a few hundred labels? → Sentence embeddings from a pretrained model, then a simple classifier or cosine similarity.',
      'Do you need the best possible accuracy, have thousands of labels and a GPU, and can maintain a deep-learning stack? → Fine-tuned transformer representations (requires deep learning).',
      'Do you need to explain predictions word by word to auditors? Prefer TF-IDF / BoW with a linear model.',
      'Whatever you choose, benchmark against TF-IDF + logistic regression first.',
    ],
    example: 'A Bengaluru insurer classifies claim notes into 12 categories with 25,000 labelled notes. TF-IDF + logistic regression gives macro-F1 0.86 in minutes on a laptop. Sentence embeddings + logistic regression give 0.88. A fine-tuned transformer gives 0.91 but needs a GPU and a deep-learning pipeline. They ship TF-IDF first, and revisit the transformer only because the 5-point error reduction is worth ₹40 lakh a year in manual review time.',
    pitfalls: [
      'Jumping to transformers before establishing a TF-IDF baseline — you cannot tell whether the extra complexity pays off.',
      'Using word counts for a similarity/search task where synonyms and paraphrases matter.',
      'Ignoring inference cost: a transformer that takes 200 ms per document may be too slow for 10 million documents a day.',
    ],
    related: ['tf-idf', 'bag-of-words', 'sentence-embeddings', 'transformer-representations', 'word-embeddings', 'text-features'],
    next: ['tf-idf', 'bag-of-words', 'sentence-embeddings'],
  },

  'text-cleaning': {
    summary: 'Remove noise from raw text — HTML tags, URLs, emails, extra whitespace, junk characters — while keeping the words that carry meaning.',
    simple: 'Text scraped from websites, apps or emails is full of things that are not language: HTML tags, links, phone numbers, signatures, repeated punctuation. Text cleaning strips or replaces these so the model focuses on the actual message.',
    why: 'Noise inflates the vocabulary with useless tokens (every URL becomes a unique "word"), dilutes the signal and can even leak information (for example, an agent\'s signature that perfectly correlates with a ticket category). Cleaning makes features more general and models more robust.',
    how: [
      'Look at 50–100 raw examples to see what noise actually occurs in your data.',
      'Strip HTML tags and decode entities (`&amp;` → `&`).',
      'Replace URLs, emails, phone numbers and order IDs with placeholder tokens (e.g. `URL`, `EMAIL`, `NUM`) rather than deleting them — their presence can be informative.',
      'Normalise unicode and repeated characters ("sooooo" → "soo"), and collapse whitespace.',
      'Decide carefully about punctuation, emojis and numbers — "!!!" and "😡" carry sentiment; amounts may matter.',
      'Wrap the cleaning function so it runs identically in training and production (e.g. as `preprocessor=` in the vectorizer).',
    ],
    whenToUse: [
      'Scraped web text, emails, chat logs, social media posts',
      'Before Bag of Words or TF-IDF, where every distinct string becomes a feature',
      'When you see junk tokens dominating the vocabulary',
    ],
    whenToAvoid: [
      'Heavy cleaning before transformer models, which are trained on natural, messy text and use punctuation and casing',
      'Removing elements (emojis, numbers, punctuation) that carry signal for your task',
    ],
    pros: ['Smaller, cleaner vocabulary', 'Removes spurious, leaky patterns', 'Cheap to run with regex'],
    cons: ['Over-cleaning destroys signal', 'Rules need maintenance as data changes', 'Language- and domain-specific'],
    example: 'A Gurugram food-delivery app trains a complaint classifier on chat transcripts. Before cleaning, the top features for "refund" included the URL of the refund-policy page that agents pasted. After replacing URLs with a `URL` token and removing agent signatures, accuracy on new chats rose from 78% to 85% because the model learned from customer words instead.',
    code: String.raw`import re
import html

def clean_text(s):
    s = html.unescape(s)                                  # &amp; -> &
    s = re.sub(r"<[^>]+>", " ", s)                        # strip HTML tags
    s = re.sub(r"https?://\S+|www\.\S+", " URL ", s)      # URLs -> token
    s = re.sub(r"\S+@\S+\.\S+", " EMAIL ", s)              # emails -> token
    s = re.sub(r"\b\d{10}\b", " PHONE ", s)               # 10-digit mobile numbers
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)                  # sooooo -> soo
    s = re.sub(r"\s+", " ", s).strip()                    # collapse whitespace
    return s

raw = [
    "<p>Order NOT delivered!!!! Call me on 9876543210</p>",
    "Refund pls &amp; check https://example.com/refund-policy sooooo slow",
    "Mail me at riya.k@example.com    thanks",
]
for r in raw:
    print(repr(clean_text(r)))`,
    output: 'Prints the cleaned strings: HTML tags removed, the phone number replaced with PHONE, "!!!!" shortened to "!!", "&amp;" decoded to "&", the URL replaced with URL, "sooooo" shortened to "soo", the email replaced with EMAIL, and extra spaces collapsed.',
    pitfalls: [
      'Deleting all punctuation and emojis in sentiment tasks where "!!!" and "😡" are strong signals.',
      'Cleaning the training data in a notebook but forgetting to apply the same function in production.',
      'Writing regexes that are too greedy (e.g. removing everything between two `<` characters in maths text).',
    ],
    related: ['lowercasing', 'tokenization', 'stopword-removal', 'inconsistent-values', 'text-features'],
    next: ['lowercasing', 'tokenization'],
    nextText: 'With noise removed, normalise case and split text into tokens.',
  },

  'lowercasing': {
    summary: 'Convert all text to lower case so "Refund", "REFUND" and "refund" count as the same word.',
    simple: 'Computers treat "Delivery" and "delivery" as completely different strings. Lowercasing makes them identical, which shrinks the vocabulary and pools the evidence for each word. It is the default in scikit-learn\'s CountVectorizer and TfidfVectorizer.',
    why: 'Without lowercasing, each word is split across several case variants, each with fewer examples, so the model learns less from each. For count-based features this is pure waste in most tasks. However, case sometimes carries meaning — "US" vs "us", "Apple" the company vs "apple" the fruit, or SHOUTING as an anger signal.',
    how: [
      'Apply `str.lower()` (or `str.casefold()` for more aggressive unicode handling, e.g. German ß).',
      'In sklearn, `CountVectorizer(lowercase=True)` is the default — no extra code needed.',
      'If shouting matters, compute a feature like "share of uppercase letters" before lowercasing.',
      'For transformer models, use the casing the pretrained model expects ("uncased" models lowercase internally; "cased" models must not be lowercased).',
    ],
    whenToUse: [
      'Bag of Words and TF-IDF features for most classification tasks',
      'Small or medium datasets where pooling evidence matters',
      'User-generated text with inconsistent casing',
    ],
    whenToAvoid: [
      'Named-entity tasks or domains where case distinguishes meaning (tickers, acronyms, product codes)',
      'Inputs to cased transformer models',
    ],
    pros: ['Shrinks vocabulary and sparsity', 'Pools evidence across case variants', 'Trivial and fast'],
    cons: ['Loses acronym / proper-noun information', 'Loses "shouting" as a sentiment signal', 'Not always appropriate for deep models'],
    example: 'In 60,000 Swiggy-style app reviews, the word "late" appears as "late", "Late" and "LATE". Lowercasing merged them, cutting the TF-IDF vocabulary from 41,000 to 33,000 terms and slightly improving F1; a separate `caps_ratio` feature preserved the anger signal from all-caps reviews.',
    code: String.raw`from sklearn.feature_extraction.text import CountVectorizer

docs = ["Delivery was LATE", "late delivery again", "Late Delivery!!", "WORST service ever"]

keep_case = CountVectorizer(lowercase=False).fit(docs)
lower = CountVectorizer(lowercase=True).fit(docs)
print("Case kept :", sorted(keep_case.vocabulary_))
print("Lowercased:", sorted(lower.vocabulary_))

# Keep the 'shouting' signal as its own feature before lowercasing
caps_ratio = [sum(c.isupper() for c in d) / max(1, sum(c.isalpha() for c in d)) for d in docs]
print("caps_ratio:", [round(x, 2) for x in caps_ratio])`,
    output: 'With case kept, the vocabulary has separate entries such as "Delivery", "delivery", "LATE", "Late" and "late" (10 terms); lowercased it shrinks to 7 terms. The caps_ratio list shows the all-caps "WORST service ever" and "Delivery was LATE" rows have much higher uppercase shares.',
    pitfalls: [
      'Lowercasing before a cased transformer model and losing accuracy.',
      'Lowercasing product codes or tickers ("IT" sector vs the word "it").',
    ],
    related: ['text-cleaning', 'tokenization', 'bag-of-words', 'tf-idf'],
    next: ['tokenization'],
    nextText: 'Next, split the normalised text into tokens.',
  },

  'tokenization': {
    summary: 'Split text into units (tokens) — words, characters or sub-words — that become the building blocks of every text representation.',
    simple: 'Tokenization chops a sentence into pieces. "Order not delivered yet" becomes ["order", "not", "delivered", "yet"]. Every later step — counting words, n-grams, embeddings — works on these tokens, so how you split matters more than it seems.',
    why: 'Naive splitting on spaces keeps punctuation glued to words ("delivered!" ≠ "delivered") and fails on contractions, hashtags and languages without spaces. Different tasks need different units: words for TF-IDF, characters for typo-heavy or mixed-language text (Hinglish), and sub-words for transformers so rare words can still be represented.',
    how: [
      'Word tokenization: split on runs of letters and digits with a regex, e.g. `re.findall(' + String.raw`r"\w+"` + ', text)`.',
      'sklearn vectorizers tokenize with `token_pattern=' + String.raw`r"(?u)\b\w\w+\b"` + '` by default (words of 2+ characters) — note this drops 1-character tokens like "a" or "5".',
      'Change `token_pattern` (or pass `tokenizer=`) to keep things like single digits, hashtags or emoticons.',
      'Character n-grams (`analyzer="char_wb"`) handle typos and mixed-language text without a word list.',
      'Libraries like NLTK (`word_tokenize`) and spaCy handle contractions and punctuation more carefully.',
      'Transformer models use their own sub-word tokenizer (WordPiece/BPE) that splits rare words into known pieces ("unboxing" → "un", "##box", "##ing"); always use the tokenizer that came with the model.',
    ],
    whenToUse: [
      'Always — every text representation needs some tokenization',
      'Custom token patterns when the default drops meaningful tokens (ratings like "5", hashtags, emoticons)',
      'Character-level tokenization for noisy, misspelled or code-mixed text',
    ],
    whenToAvoid: [
      'Writing your own tokenizer for transformer models — use the model\'s tokenizer',
      'Overly complex rules when the default sklearn pattern works for your task',
    ],
    pros: ['Defines the vocabulary the model sees', 'Simple regex tokenizers are fast and transparent', 'Character/sub-word tokens handle unseen words'],
    cons: ['Default patterns silently drop some tokens', 'Language-specific edge cases (contractions, compounds, scripts)', 'Character n-grams create much larger feature spaces'],
    example: 'A Mumbai fintech classifies UPI payment notes like "rent 5k", "chai", "emi no.3". The default sklearn pattern dropped "5" and "3", losing amount and instalment hints. A custom `token_pattern=' + String.raw`r"(?u)\b\w+\b"` + '` kept them and improved category accuracy from 88% to 92%.',
    code: String.raw`import re
from sklearn.feature_extraction.text import CountVectorizer

text = "Order #42 not delivered!! Rated 1 star :( can't believe it"

print("split()      :", text.split())
print("regex \\w+    :", re.findall(r"\w+", text.lower()))

default = CountVectorizer().build_analyzer()
print("sklearn default:", default(text))

keep_single = CountVectorizer(token_pattern=r"(?u)\b\w+\b").build_analyzer()
print("keep 1-char  :", keep_single(text))

chars = CountVectorizer(analyzer="char_wb", ngram_range=(3, 3)).build_analyzer()
print("char 3-grams of 'delivered':", chars("delivered"))`,
    output: '`split()` keeps punctuation attached ("delivered!!", ":("). The regex version gives clean lowercase words but splits "can\'t" into "can" and "t". The sklearn default drops single-character tokens like "1" and "t"; the custom pattern keeps them. The character 3-grams show pieces like " de", "del", "eli" … "ed ", which still match a typo such as "deliverd".',
    pitfalls: [
      'Not noticing that the default sklearn pattern drops 1-character tokens such as ratings or "C" (the language).',
      'Tokenizing training and production text with different rules.',
      'Using a different tokenizer from the one a pretrained transformer was trained with.',
    ],
    related: ['text-cleaning', 'n-grams', 'stopword-removal', 'bag-of-words', 'transformer-representations'],
    next: ['stopword-removal', 'n-grams'],
    nextText: 'With tokens in hand, decide which to drop (stopwords) and which phrases to keep (n-grams).',
  },

  'stopword-removal': {
    summary: 'Drop very common words ("the", "is", "and") that carry little meaning — but keep negations like "not" for sentiment.',
    simple: 'Stopwords are extremely frequent words that appear in almost every document: "the", "a", "is", "of". Removing them shrinks the vocabulary and lets the model focus on content words like "refund", "late" or "broken". But some "stopwords" matter: "not good" means the opposite of "good".',
    why: 'In Bag of Words, stopwords dominate the counts while telling you almost nothing about the class. Removing them reduces noise and memory. TF-IDF already down-weights them automatically, though, and blindly removing standard lists can delete words that are crucial for your task.',
    how: [
      'Start without removal as a baseline.',
      'Try sklearn\'s built-in list: `CountVectorizer(stop_words="english")` (318 words).',
      'Inspect the list: it contains negations such as "not", "no", "nor" — remove those from the list for sentiment tasks.',
      'Use a custom list: `stop_words=custom_list`, adding domain-specific filler (e.g. "sir", "madam", "pls", "hi").',
      'Alternatively, let the data decide: `max_df=0.9` drops words appearing in more than 90% of documents.',
      'Compare cross-validated scores with and without removal; keep whichever is better.',
    ],
    whenToUse: [
      'Bag of Words / Naive Bayes on topic-style tasks (news category, ticket routing)',
      'Keyword extraction and topic modelling, where stopwords clutter the output',
      'Very large corpora where vocabulary size is a concern',
    ],
    whenToAvoid: [
      'Sentiment analysis, unless negations are kept',
      'Transformer or embedding models, which use function words for meaning',
      'Short texts (search queries, product titles) where every word counts',
    ],
    pros: ['Smaller vocabulary and faster training', 'Cleaner top-feature lists and topic models', 'Easy to configure'],
    cons: ['Standard lists remove negations and other meaningful words', 'Gains are often small with TF-IDF', 'Lists are language-specific (Hindi/Hinglish need custom lists)'],
    example: 'A Jaipur hotel chain\'s sentiment model on 18,000 reviews scored 0.89 F1 with no stopword removal and 0.84 with sklearn\'s English list — because "not clean" and "no hot water" became "clean" and "hot water". A custom list that kept negations scored 0.89 with a 25% smaller vocabulary.',
    code: String.raw`from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

print("Built-in list size:", len(ENGLISH_STOP_WORDS))
print("Negations in list:", sorted(w for w in ["not", "no", "nor", "never", "cannot"] if w in ENGLISH_STOP_WORDS))

docs = ["The room was not clean", "The room was clean and the staff was good"]
std = CountVectorizer(stop_words="english").fit(docs)
print("Standard list keeps:", sorted(std.vocabulary_))

custom = list(ENGLISH_STOP_WORDS - {"not", "no", "nor", "never", "cannot"})
keep_neg = CountVectorizer(stop_words=custom).fit(docs)
print("Negations kept     :", sorted(keep_neg.vocabulary_))`,
    output: 'The built-in list has 318 words and includes "not", "no", "nor", "never" and "cannot". With the standard list, both reviews reduce to similar words ("room", "clean", "staff", "good") — the negative review loses its "not". The custom list keeps "not", so the negative review remains distinguishable.',
    pitfalls: [
      'Using `stop_words="english"` for sentiment and silently deleting "not".',
      'Applying an English list to Hinglish or Hindi text, where it removes almost nothing useful.',
      'Removing stopwords before n-grams, which turns "not good" into just "good".',
    ],
    related: ['tokenization', 'n-grams', 'tf-idf', 'bag-of-words', 'stemming'],
    next: ['stemming', 'lemmatization'],
    nextText: 'Next, reduce words to a common base form with stemming or lemmatization.',
  },

  'stemming': {
    summary: 'Chop words down to a crude root by stripping suffixes ("delivering", "delivered" → "deliv") to merge related forms.',
    simple: 'Stemming cuts off word endings using simple rules, so "refunds", "refunded" and "refunding" all become "refund". The result is not always a real word ("deliveri"), but it lets the model treat related word forms as one feature.',
    why: 'Each inflected form of a word would otherwise be a separate feature with its own, smaller count. Merging them pools the evidence, which helps most when data is limited. Stemming is fast because it uses rules, not a dictionary.',
    how: [
      'Tokenize and lowercase first.',
      'Apply a rule-based stemmer to each token — the Porter or Snowball stemmer from NLTK (`pip install nltk`; no extra data download needed).',
      'The rules strip common suffixes in steps: plurals ("-s", "-es"), past tense ("-ed"), "-ing", "-ational" → "-ate", and so on.',
      'Plug it into sklearn with a custom analyzer or tokenizer so the same stemming runs in training and production.',
      'Compare cross-validated scores with and without stemming.',
    ],
    whenToUse: [
      'Bag of Words / TF-IDF with small or medium datasets',
      'Search and keyword matching, where "refunding" should match "refund"',
      'English text where speed matters more than linguistic precision',
    ],
    whenToAvoid: [
      'You need readable features or outputs (stems like "deliveri" confuse stakeholders)',
      'Embedding or transformer models — they handle word forms themselves',
      'Languages or scripts the stemmer does not support',
    ],
    pros: ['Very fast, rule-based, no dictionary', 'Reduces vocabulary and sparsity', 'Often helps recall in search'],
    cons: ['Over-stemming merges different words ("university", "universe" → "univers")', 'Produces non-words', 'Under-stemming misses irregular forms ("ran" vs "run")'],
    example: 'A Chennai legal-tech startup searching 200,000 court orders found that queries for "appeal" missed documents saying "appealed" or "appealing". Porter stemming merged them, raising search recall from 71% to 88% with negligible speed cost.',
    code: String.raw`# Requires: pip install nltk   (PorterStemmer needs no data download)
from nltk.stem import PorterStemmer, SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer

porter = PorterStemmer()
words = ["delivering", "delivered", "delivery", "refunds", "refunded", "university", "universe", "ran"]
print({w: porter.stem(w) for w in words})
print("Snowball:", SnowballStemmer("english").stem("generously"))

base = CountVectorizer().build_analyzer()
stem_analyzer = lambda doc: [porter.stem(t) for t in base(doc)]
docs = ["Refund not delivered", "refunds delayed, delivery late", "refunded after delivering"]
print("Plain vocab  :", sorted(CountVectorizer().fit(docs).vocabulary_))
print("Stemmed vocab:", sorted(CountVectorizer(analyzer=stem_analyzer).fit(docs).vocabulary_))`,
    output: 'Shows stems like delivering/delivered → "deliv", delivery → "deliveri", refunds/refunded → "refund", and both university and universe → "univers" (over-stemming); "ran" stays "ran" (irregular form missed). The stemmed vocabulary is noticeably smaller than the plain one because refund/refunds/refunded collapse into one feature.',
    pitfalls: [
      'Stemming before feeding text to a transformer model.',
      'Showing stemmed tokens in dashboards or keyword reports where non-words confuse users.',
      'Stemming in training but not at prediction time (use an analyzer inside the Pipeline).',
    ],
    related: ['lemmatization', 'tokenization', 'stopword-removal', 'bag-of-words', 'tf-idf'],
    next: ['lemmatization', 'n-grams'],
    nextText: 'Lemmatization is the dictionary-based, more accurate alternative; compare the two.',
  },

  'lemmatization': {
    summary: 'Reduce words to their dictionary form (lemma) using vocabulary and grammar — "ran" → "run", "better" → "good", "studies" → "study".',
    simple: 'Lemmatization is the careful cousin of stemming. Instead of chopping endings, it looks words up in a dictionary and uses grammar (is this a noun or a verb?) to return the proper base form. "Studies" becomes "study" (not "studi"), and "was" becomes "be".',
    why: 'Like stemming, it merges word forms so evidence is pooled, but without producing non-words or merging unrelated words. That makes features readable and more precise — useful when people will look at the top words, or when irregular forms ("went/go", "mice/mouse") matter.',
    how: [
      'Tokenize the text and tag each token with its part of speech (noun, verb, adjective…).',
      'Look up the lemma for the token and its part of speech in a dictionary (spaCy\'s lookup tables, WordNet in NLTK).',
      'spaCy: `nlp = spacy.load("en_core_web_sm")` (download with `python -m spacy download en_core_web_sm`), then `[t.lemma_ for t in nlp(text)]`.',
      'NLTK: `WordNetLemmatizer().lemmatize(word, pos="v")` — requires `nltk.download("wordnet")` and the right POS, otherwise it assumes noun.',
      'Use the lemmatized text as input to CountVectorizer / TfidfVectorizer.',
      'For large corpora, process in batches (`nlp.pipe`) and disable unneeded components for speed.',
    ],
    whenToUse: [
      'You need human-readable features (keyword reports, topic models)',
      'Text with many irregular forms',
      'Small datasets where merging forms helps and precision matters',
    ],
    whenToAvoid: [
      'Very large corpora on a tight time budget — stemming or no normalisation is much faster',
      'Embedding or transformer models, which handle word forms themselves',
      'Languages without a good lemmatizer model',
    ],
    pros: ['Produces real dictionary words', 'Handles irregular forms correctly', 'More precise than stemming, fewer wrong merges'],
    cons: ['Slower (needs POS tagging)', 'Needs language models / dictionaries to be installed', 'Gains over stemming are often small for classification accuracy'],
    example: 'A Kolkata publishing house builds topic models over 50,000 reader comments. With stemming, editors saw topics labelled "stori", "charact", "happi"; with spaCy lemmatization the same topics read "story", "character", "happy", and editors could act on them without a data scientist translating.',
    code: String.raw`# Requires: pip install spacy && python -m spacy download en_core_web_sm
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

docs = ["The kids were running and studies were better",
        "She ran faster than the other children",
        "Our studies show better results"]

lemmatized = [" ".join(t.lemma_.lower() for t in d if not t.is_punct) for d in nlp.pipe(docs)]
for original, lem in zip(docs, lemmatized):
    print(f"{original!r}\n -> {lem!r}")

vec = TfidfVectorizer().fit(lemmatized)
print("Vocabulary:", sorted(vec.vocabulary_))`,
    output: 'Each sentence is printed with its lemmatized form, e.g. "were running" → "be run", "studies" → "study", "ran" → "run", "children" → "child", "better" → "well" or "good" depending on context. The vocabulary contains readable base forms instead of several inflected variants.',
    pitfalls: [
      'Calling NLTK\'s WordNetLemmatizer without a POS tag — it then treats every word as a noun ("running" stays "running").',
      'Running a full spaCy pipeline (parser, NER) when you only need lemmas — much slower.',
      'Expecting lemmatization to fix spelling mistakes; it does not.',
    ],
    related: ['stemming', 'tokenization', 'stopword-removal', 'tf-idf', 'bag-of-words'],
    next: ['n-grams', 'dec-text-representation'],
    nextText: 'With normalised tokens, add n-grams and choose a representation.',
  },

  'n-grams': {
    summary: 'Use sequences of n consecutive tokens ("not good", "cash on delivery") as features so word order and short phrases are captured.',
    simple: 'Bag of Words ignores word order, so "not good" and "good, not bad" look similar. N-grams add short sequences as features: unigrams are single words, bigrams are pairs ("not good"), trigrams are triples ("cash on delivery"). This captures negations and fixed phrases cheaply.',
    why: 'Many meanings live in phrases, not single words: "not happy", "credit card", "out of stock". Unigram features cannot represent these. Bigrams often give a noticeable accuracy boost to TF-IDF models, at the cost of a much larger vocabulary.',
    how: [
      'Set `ngram_range=(1, 2)` in CountVectorizer/TfidfVectorizer to include unigrams and bigrams.',
      'The vectorizer slides a window of size n over the token list and records each sequence.',
      'Control vocabulary growth with `min_df` (drop n-grams seen in fewer than k documents) and `max_features`.',
      'Avoid removing stopwords first if they form part of meaningful phrases ("not", "on").',
      'For noisy or mixed-language text, try character n-grams: `analyzer="char_wb", ngram_range=(2, 5)`.',
      'Compare (1,1), (1,2) and (1,3) with cross-validation; trigrams rarely help unless data is large.',
    ],
    whenToUse: [
      'Sentiment analysis (negations) and intent detection (phrases)',
      'TF-IDF / BoW baselines with enough data',
      'Character n-grams for typos, spelling variants and Hinglish',
    ],
    whenToAvoid: [
      'Very small datasets, where most n-grams appear once and add noise',
      'Embedding or transformer models, which model word order themselves',
    ],
    pros: ['Captures negation and multi-word phrases', 'Usually a cheap accuracy boost for linear text models', 'Character n-grams are robust to misspellings'],
    cons: ['Vocabulary grows very quickly', 'Most n-grams are rare and sparse', 'Still only captures very local order'],
    example: 'A Noida edtech company classifies 30,000 app-store reviews. Unigram TF-IDF reached 0.82 F1; adding bigrams ("not working", "worth money", "too costly") raised it to 0.87 while `min_df=3` kept the vocabulary at 45,000 features.',
    code: String.raw`from sklearn.feature_extraction.text import CountVectorizer

docs = ["food was not good", "food was good not bad", "cash on delivery not available"]

for rng in [(1, 1), (1, 2), (2, 2)]:
    vec = CountVectorizer(ngram_range=rng).fit(docs)
    print(rng, len(vec.vocabulary_), "features")

bi = CountVectorizer(ngram_range=(2, 2)).fit(docs)
print("Bigrams:", sorted(bi.vocabulary_))

chars = CountVectorizer(analyzer="char_wb", ngram_range=(3, 3))
X = chars.fit_transform(["delivery", "delivry", "dilevery"])
print("Shared char 3-grams (delivery vs delivry):", int(X[0].multiply(X[1]).sum()))`,
    output: 'Unigrams give 9 features; unigrams + bigrams roughly double that; bigrams alone list phrases like "not good", "good not", "cash on", "on delivery" — so "not good" and "good not" are now distinct. The last line shows the misspelling "delivry" still shares several character 3-grams with "delivery".',
    pitfalls: [
      'Removing stopwords before building bigrams ("not good" → "good").',
      'Setting ngram_range to (1, 3) on a small dataset without `min_df`, creating hundreds of thousands of one-off features.',
    ],
    related: ['tokenization', 'bag-of-words', 'tf-idf', 'stopword-removal', 'feature-crosses'],
    next: ['dec-text-representation', 'tf-idf'],
    nextText: 'N-grams are a setting of the vectorizer; now choose the representation itself.',
  },

  'bag-of-words': {
    summary: 'Represent each document as a vector of word counts (CountVectorizer) — simple, interpretable, and the natural input for Multinomial Naive Bayes.',
    simple: 'Bag of Words (BoW) throws all the words of a document into a "bag", ignores their order, and counts how often each vocabulary word appears. Each document becomes a long row of numbers, mostly zeros. Despite its simplicity, it works well for many classification tasks, especially with Naive Bayes.',
    why: 'Models need fixed-length numeric vectors, but documents have different lengths. BoW solves this by building one shared vocabulary and describing every document by its counts over that vocabulary. Counts are exactly what Multinomial Naive Bayes models, which makes this pair a fast and strong baseline for spam detection, ticket routing and similar tasks.',
    how: [
      'Fit `CountVectorizer` on the training documents: it tokenizes, lowercases and builds the vocabulary (word → column index).',
      'Transform each document into a sparse vector: entry j = number of times word j appears.',
      'Words not in the training vocabulary are ignored at prediction time.',
      'Control size with `min_df`, `max_df`, `max_features` and `ngram_range`.',
      'Use `binary=True` for presence/absence (good for Bernoulli Naive Bayes and short texts).',
      'Feed the sparse matrix to MultinomialNB, logistic regression or a linear SVM inside a Pipeline.',
    ],
    whenToUse: [
      'Multinomial or Bernoulli Naive Bayes classifiers',
      'Quick baselines for spam, topic or intent classification',
      'Topic models (LDA expects raw counts)',
    ],
    whenToAvoid: [
      'Long documents of varying length with linear models — raw counts favour long documents; TF-IDF normalises',
      'Tasks where meaning, synonyms or word order dominate',
    ],
    pros: ['Very simple and interpretable', 'Fast to compute; sparse and memory-efficient', 'Perfect match for Naive Bayes'],
    cons: ['Ignores word order (beyond n-grams)', 'Treats synonyms as unrelated', 'Common words dominate counts; vocabulary can be huge'],
    math: {
      formulas: [{ label: 'Document vector', tex: String.raw`x_{d,j} = \text{count}(w_j, d),\qquad j = 1,\dots,|V|` }],
      symbols: [[String.raw`x_{d,j}`, 'count of vocabulary word j in document d'], [String.raw`|V|`, 'vocabulary size (number of columns)']],
      notes: 'The matrix has one row per document and |V| columns; typically more than 99% of entries are zero, so it is stored sparse.',
    },
    example: 'A Bengaluru bank\'s SMS spam filter uses CountVectorizer + MultinomialNB on 80,000 labelled messages. It trains in 2 seconds, catches 96% of spam ("Congratulations! You won ₹50,000 cashback, click now") and its top words per class are easy to show to the compliance team.',
    code: String.raw`from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

train = ["win cash prize now", "claim your free cashback offer now", "free prize click link",
         "meeting moved to monday", "please send the invoice", "lunch at 1 tomorrow?",
         "your otp is 4321 do not share", "congratulations you won free cash"]
labels = ["spam", "spam", "spam", "ham", "ham", "ham", "ham", "spam"]

vec = CountVectorizer()
X = vec.fit_transform(train)
print("Vocabulary size:", len(vec.vocabulary_), "| matrix shape:", X.shape)
print("Row 0 non-zero counts:", {w: int(X[0, i]) for w, i in vec.vocabulary_.items() if X[0, i]})

model = make_pipeline(CountVectorizer(), MultinomialNB()).fit(train, labels)
tests = ["free cash offer click now", "send invoice by monday"]
print(dict(zip(tests, model.predict(tests))))`,
    output: 'Prints the vocabulary size (31 words) and the 8 × 31 sparse matrix shape, the non-zero counts for the first message (win, cash, prize, now = 1 each), and predicts "spam" for "free cash offer click now" and "ham" for "send invoice by monday".',
    pitfalls: [
      'Fitting the vectorizer on all data (including test) — vocabulary and document frequencies leak.',
      'Using raw counts with long and short documents mixed in a linear model (consider TF-IDF or normalisation).',
      'Letting the vocabulary grow without `min_df`/`max_features` on a large corpus.',
    ],
    related: ['tf-idf', 'multinomial-nb', 'n-grams', 'tokenization', 'bernoulli-nb', 'naive-bayes'],
    next: ['multinomial-nb', 'tf-idf'],
    nextText: 'Pair counts with Multinomial Naive Bayes, or move to TF-IDF for linear models.',
  },

  'tf-idf': {
    summary: 'Weight each word by how often it appears in a document (TF) times how rare it is across documents (IDF); the standard strong text baseline.',
    simple: 'TF-IDF improves on word counts by asking two questions: how often does this word appear in this document (term frequency), and how rare is it across all documents (inverse document frequency)? Words like "the" appear everywhere and get low weight; words like "refund" or "chargeback" are distinctive and get high weight. Each document vector is then scaled to length 1.',
    why: 'Raw counts let frequent, uninformative words dominate and give long documents bigger vectors. TF-IDF down-weights common words automatically (often making stopword lists unnecessary) and normalises for length, which is exactly what linear models like logistic regression and linear SVM need. TF-IDF + logistic regression is the baseline every text classifier should beat.',
    how: [
      'Fit `TfidfVectorizer` on the training documents (tokenizes, builds vocabulary, counts document frequencies).',
      'TF: the raw count of term t in document d (or 1 + log(count) with `sublinear_tf=True`).',
      String.raw`IDF with sklearn's default smooth_idf=True: $\ln\frac{1+n}{1+\text{df}(t)} + 1$ — as if one extra document contained every term, which avoids division by zero.`,
      'Multiply TF × IDF for every term in every document.',
      'L2-normalise each document vector (`norm="l2"`), so every document has length 1.',
      'Feed the sparse matrix to LogisticRegression or LinearSVC inside a Pipeline; tune `C`, `ngram_range`, `min_df`.',
    ],
    whenToUse: [
      'Text classification baseline (sentiment, intent, topic, spam)',
      'Keyword extraction and simple document similarity (cosine on TF-IDF vectors)',
      'Linear models and any situation needing speed and interpretability',
    ],
    whenToAvoid: [
      'Tasks that depend on meaning beyond exact words (paraphrases, synonyms, semantic search)',
      'Very short texts with tiny vocabularies, where embeddings often generalise better',
      'As input to Multinomial Naive Bayes when you want its probabilistic count interpretation (it still often works, though)',
    ],
    pros: ['Strong accuracy for its simplicity', 'Fast, sparse, scales to millions of documents', 'Interpretable: top-weighted words explain predictions', 'Reduces the need for stopword removal'],
    cons: ['No notion of meaning or synonyms', 'Word order only via n-grams', 'Vocabulary is fixed at fit time; new words are ignored'],
    math: {
      formulas: [
        { label: 'Smoothed IDF (sklearn default)', tex: String.raw`\text{idf}(t) = \ln\frac{1+n}{1+\text{df}(t)} + 1` },
        { label: 'TF-IDF weight', tex: String.raw`\text{tfidf}(t,d) = \text{tf}(t,d)\cdot \text{idf}(t)` },
        { label: 'L2 normalisation', tex: String.raw`\mathbf{v}_d \leftarrow \frac{\mathbf{v}_d}{\lVert \mathbf{v}_d \rVert_2}` },
      ],
      symbols: [
        ['n', 'number of training documents'],
        [String.raw`\text{df}(t)`, 'number of documents containing term t'],
        [String.raw`\text{tf}(t,d)`, 'count of t in document d (1 + ln count if sublinear_tf=True)'],
        [String.raw`\mathbf{v}_d`, 'TF-IDF vector of document d'],
      ],
      notes: 'The "+1" at the end means a term that appears in every document still gets weight 1, not 0. Textbook TF-IDF uses log(n/df) without smoothing, so numbers from sklearn differ slightly from hand calculations in older references.',
    },
    example: 'A Hyderabad telecom routes 1.2 lakh support chats a month into 9 queues. TF-IDF (unigrams + bigrams, min_df=3) with logistic regression reaches 89% accuracy, trains in 40 seconds and shows agents the top words behind each routing decision ("port", "mnp", "otp" for the porting queue).',
    code: String.raw`import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

docs = ["refund not received", "refund processed", "delivery late", "delivery late again refund"]
vec = TfidfVectorizer()
X = vec.fit_transform(docs)
print("IDF per term:", {t: round(float(vec.idf_[i]), 3) for t, i in sorted(vec.vocabulary_.items())})

# Check sklearn's formula by hand for "refund": appears in 3 of 4 docs
n, df_refund = 4, 3
print("Manual idf(refund):", round(np.log((1 + n) / (1 + df_refund)) + 1, 3))
print("Row lengths (L2 norm):", np.round(np.sqrt(X.multiply(X).sum(axis=1)).A1, 3))

train = ["money not refunded yet", "where is my refund", "refund still pending",
         "order arrived late", "delivery boy was late", "package delayed by 3 days"]
y = ["refund", "refund", "refund", "delivery", "delivery", "delivery"]
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression()).fit(train, y)
print(clf.predict(["refund not received yet", "my order is late"]))`,
    output: 'The IDF table shows "refund" (in 3 of 4 docs) with the lowest weight, about 1.223, and rare words like "processed" or "received" with the highest, about 1.916. The manual formula reproduces 1.223 exactly. Every row has L2 norm 1.0. The classifier predicts ["refund", "delivery"] for the two new messages.',
    pitfalls: [
      'Fitting the vectorizer on train + test, which leaks document frequencies.',
      'Expecting the IDF values to match textbook formulas — sklearn adds smoothing and +1.',
      'Forgetting that unseen words at prediction time are silently ignored; monitor vocabulary drift.',
      'Applying StandardScaler to TF-IDF output, which destroys sparsity and the normalisation.',
    ],
    related: ['bag-of-words', 'n-grams', 'logistic-regression', 'linear-svm', 'dec-text-representation', 'norms'],
    next: ['logistic-regression', 'linear-svm'],
    nextText: 'TF-IDF features are built for linear models — logistic regression or a linear SVM is the natural next step.',
  },

  'word-embeddings': {
    summary: 'Dense vectors (e.g. 100–300 numbers) per word, learned by Word2Vec or GloVe so that words used in similar contexts get similar vectors.',
    simple: 'In Bag of Words, "cheap" and "affordable" are unrelated columns. Word embeddings give each word a short list of numbers learned from millions of sentences, arranged so that words used in similar contexts end up close together. "Cheap" and "affordable" get similar vectors, so a model can generalise from one to the other.',
    why: 'Sparse count vectors cannot express that two different words mean similar things, so models need many labelled examples to learn each synonym separately. Embeddings bring knowledge from huge unlabelled corpora, which helps when labelled data is limited. They are a stepping stone between counts and full transformer models.',
    how: [
      'Word2Vec trains a small model to predict a word from its neighbours (CBOW) or neighbours from a word (skip-gram); the learned weights become the word vectors.',
      'GloVe builds a word co-occurrence matrix from a corpus and factorises it into vectors.',
      'Use pretrained vectors (GloVe, fastText — fastText also handles misspellings via character n-grams) or train your own with `gensim.models.Word2Vec` on domain text.',
      'To represent a document, average (or TF-IDF-weight) the vectors of its words.',
      'Feed the document vectors to logistic regression, SVM or gradient boosting.',
      'Measure similarity between words or documents with cosine similarity.',
    ],
    whenToUse: [
      'Limited labelled data but plenty of related unlabelled text',
      'Synonyms and paraphrases matter',
      'Lightweight semantic features without a deep-learning stack',
    ],
    whenToAvoid: [
      'Large labelled datasets where TF-IDF already does as well',
      'When word sense depends on context ("bank" of a river vs a bank) — static embeddings give one vector per word',
      'You need sentence-level meaning — sentence embeddings are usually better',
    ],
    pros: ['Captures similarity between words', 'Compact dense vectors', 'Pretrained vectors bring outside knowledge'],
    cons: ['One vector per word regardless of context', 'Averaging loses word order and negation', 'Pretrained vectors may miss domain or Hinglish vocabulary'],
    math: {
      formulas: [{ label: 'Cosine similarity', tex: String.raw`\cos(\mathbf{u},\mathbf{v}) = \frac{\mathbf{u}\cdot\mathbf{v}}{\lVert\mathbf{u}\rVert\,\lVert\mathbf{v}\rVert}` }],
      symbols: [[String.raw`\mathbf{u},\mathbf{v}`, 'two word or document vectors']],
      notes: '1 means same direction (very similar), 0 means unrelated, −1 opposite.',
    },
    example: 'A Kochi travel portal has only 1,200 labelled reviews. TF-IDF + logistic regression gets 0.74 F1; averaged pretrained fastText vectors + logistic regression reach 0.80 because reviews saying "affordable" benefit from training examples that said "cheap" and "budget".',
    code: String.raw`import numpy as np

# Toy 3-d vectors standing in for pretrained 300-d embeddings.
# Real usage:  from gensim.models import Word2Vec
#              model = Word2Vec(sentences, vector_size=100, window=5, min_count=2)
#              vec = model.wv["refund"]
emb = {
    "cheap":      np.array([0.9, 0.1, 0.0]),
    "affordable": np.array([0.85, 0.15, 0.05]),
    "expensive":  np.array([-0.8, 0.2, 0.1]),
    "hotel":      np.array([0.1, 0.9, 0.2]),
    "room":       np.array([0.05, 0.85, 0.3]),
}
cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
print(f"cheap vs affordable: {cos(emb['cheap'], emb['affordable']):.2f}")
print(f"cheap vs expensive : {cos(emb['cheap'], emb['expensive']):.2f}")

def doc_vector(text):
    vecs = [emb[w] for w in text.lower().split() if w in emb]
    return np.mean(vecs, axis=0) if vecs else np.zeros(3)

a, b = doc_vector("cheap hotel room"), doc_vector("affordable hotel")
print(f"doc similarity: {cos(a, b):.2f}  (no word overlap except 'hotel')")`,
    output: 'cheap vs affordable has cosine ≈ 1.0 (near-synonyms), cheap vs expensive is strongly negative. The two documents score a very high similarity (~0.98) even though only "hotel" overlaps — something Bag of Words could not capture.',
    pitfalls: [
      'Averaging word vectors and expecting negation to survive ("not good" ≈ "good").',
      'Using general-English vectors for domain jargon or Hinglish, where many words are missing.',
      'Training Word2Vec on a tiny corpus — vectors are then mostly noise.',
    ],
    related: ['sentence-embeddings', 'transformer-representations', 'tf-idf', 'dot-product', 'norms', 'self-supervised-learning'],
    next: ['sentence-embeddings', 'dec-text-representation'],
    nextText: 'Sentence embeddings extend this idea to whole sentences and usually work better for documents.',
  },

  'sentence-embeddings': {
    summary: 'One dense vector per sentence or document from a pretrained model (e.g. sentence-transformers), capturing meaning for similarity, search and small-data classification.',
    simple: 'A sentence embedding model reads a whole sentence and outputs a single vector (often 384 or 768 numbers) that represents its meaning. Sentences that mean the same thing get nearby vectors even if they share no words: "my money hasn\'t come back" lands close to "refund not received". You use these vectors like any other features.',
    why: 'TF-IDF only matches exact words and averaged word vectors lose word order. Pretrained sentence models have learned from huge amounts of text which sentences are paraphrases, so they give strong features for semantic search, duplicate detection and clustering, and for classification with only a few hundred labels — without you training any neural network.',
    how: [
      'Install `sentence-transformers` and load a pretrained model, e.g. `SentenceTransformer("all-MiniLM-L6-v2")` (small, runs on CPU).',
      'Call `model.encode(list_of_texts)` to get a NumPy array of shape (n_texts, 384).',
      'For similarity/search, compare vectors with cosine similarity (normalise them first).',
      'For classification, feed the vectors to logistic regression or another sklearn model.',
      'Cache embeddings — encoding is the slow step; the downstream model is cheap.',
      'Under the hood these models are transformer neural networks; you are only using them, not training them, so no deep-learning knowledge is needed at this stage.',
    ],
    whenToUse: [
      'Semantic search, FAQ matching, duplicate ticket detection',
      'Clustering documents by topic',
      'Classification with few labels (hundreds) where meaning matters',
    ],
    whenToAvoid: [
      'You must explain predictions word by word (vectors are not interpretable)',
      'Tight latency/compute budgets at very high volume, where TF-IDF is far cheaper',
      'Highly specialised jargon or code-mixed text the pretrained model never saw (test first)',
    ],
    pros: ['Captures meaning and paraphrases', 'Works well with little labelled data', 'Plugs into ordinary sklearn models'],
    cons: ['Needs an extra library and model download', 'Slower than TF-IDF; GPU helps at scale', 'Dense vectors are not interpretable', 'Quality depends on the pretrained model\'s domain and languages'],
    example: 'A Delhi edtech support team has 300 labelled tickets and 40 FAQ answers. Matching each new ticket to the nearest FAQ by cosine similarity of MiniLM embeddings auto-answers 35% of tickets correctly; a TF-IDF matcher managed 18% because students phrase questions very differently from the FAQ text.',
    code: String.raw`# Requires: pip install sentence-transformers  (downloads a ~90 MB model on first use)
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

faqs = ["How do I get a refund?", "How can I change my delivery address?", "How to reset my password?"]
query = ["my money hasn't come back yet"]
sims = cosine_similarity(model.encode(query), model.encode(faqs))[0]
for faq, s in zip(faqs, sims):
    print(f"{s:.2f}  {faq}")

train = ["refund not received", "money not returned", "parcel delayed", "order arrived late"]
y = ["refund", "refund", "delivery", "delivery"]
clf = LogisticRegression().fit(model.encode(train), y)
print(clf.predict(model.encode(["still waiting for my cashback reversal", "courier is very slow"])))`,
    output: 'The refund FAQ gets by far the highest cosine similarity (around 0.5–0.6) to "my money hasn\'t come back yet" even though they share no keywords; the other FAQs score much lower. The classifier trained on only four examples predicts ["refund", "delivery"] for two new, differently worded messages.',
    pitfalls: [
      'Re-encoding the whole corpus on every request instead of caching embeddings.',
      'Using an English-only model on Hindi/Hinglish text — pick a multilingual model and test it.',
      'Comparing vectors from two different embedding models — they live in different spaces.',
    ],
    related: ['word-embeddings', 'transformer-representations', 'tf-idf', 'dec-text-representation', 'content-based-filtering', 'kmeans'],
    next: ['logistic-regression', 'transformer-representations'],
    nextText: 'Train a simple classifier on the embeddings; if you need more accuracy and have a GPU, consider fine-tuned transformers.',
  },

  'transformer-representations': {
    summary: 'Contextual token and sentence representations from transformer models (BERT, RoBERTa, IndicBERT), usually fine-tuned for the task — highest accuracy, but needs deep learning and a GPU.',
    simple: 'Transformers are large neural networks that read a whole sentence at once and give each word a vector that depends on its context — "bank" in "river bank" and "bank loan" gets different vectors. You can use them as frozen feature extractors or, for the best results, fine-tune the whole network on your labelled data. Fine-tuning requires deep learning (neural networks, GPUs, training loops), which you have not studied yet — treat this as a preview.',
    why: 'Contextual understanding — negation, sarcasm, long-range dependencies, word sense — is where TF-IDF and static embeddings fall short. Fine-tuned transformers set the state of the art on most text classification and extraction tasks, and multilingual models handle Indian languages. The cost is compute, latency, infrastructure and a deep-learning skill set.',
    how: [
      'Pick a pretrained checkpoint suited to your language and domain (e.g. `distilbert-base-uncased`, `xlm-roberta-base` or IndicBERT for Indian languages).',
      'Tokenize with the model\'s own sub-word tokenizer (`AutoTokenizer`), truncating to the model\'s maximum length (often 512 tokens).',
      'Feature-extraction route: run the frozen model, pool the token vectors (e.g. mean pooling) into one vector per text, and train a sklearn classifier on it.',
      'Fine-tuning route (deep learning): add a classification head and train the whole network with a small learning rate for a few epochs on a GPU (Hugging Face `Trainer`).',
      'Evaluate against your TF-IDF baseline on the same split; check latency and cost per prediction.',
      'For deployment, consider smaller/distilled models, quantisation or ONNX export.',
    ],
    whenToUse: [
      'Accuracy is critical and you have thousands of labelled examples',
      'Context, negation, sarcasm or long documents matter',
      'A GPU and an engineer comfortable with deep learning are available',
    ],
    whenToAvoid: [
      'A TF-IDF or sentence-embedding baseline already meets the business target',
      'Strict latency or cost limits at very high volume',
      'No GPU and no deep-learning expertise (start with sentence embeddings instead)',
    ],
    pros: ['State-of-the-art accuracy on most NLP tasks', 'Contextual: handles word sense and negation', 'Multilingual models cover Indian languages'],
    cons: ['Requires deep learning to fine-tune; GPUs for practical training', 'Slow and expensive at inference compared with linear models', 'Hard to interpret; large models to version and deploy'],
    example: 'A Mumbai brokerage classifies 2 lakh customer complaints a year into 25 regulatory categories. TF-IDF + logistic regression reaches macro-F1 0.81; a fine-tuned `xlm-roberta-base` (handling English, Hindi and Marathi) reaches 0.90. Fine-tuning takes 2 hours on one GPU and inference costs about ₹0.02 per complaint — worth it because misclassified complaints carry regulatory penalties.',
    code: String.raw`# Requires: pip install torch transformers   (feature-extraction route, no fine-tuning)
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression

name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name).eval()

def embed(texts):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state            # (batch, tokens, 768)
    mask = batch["attention_mask"].unsqueeze(-1)             # ignore padding tokens
    return ((hidden * mask).sum(1) / mask.sum(1)).numpy()    # mean pooling -> (batch, 768)

train = ["the app is not good at all", "absolutely loved the quick delivery",
         "worst support experience", "great service, very happy"]
y = [0, 1, 0, 1]
clf = LogisticRegression(max_iter=1000).fit(embed(train), y)
print(embed(["not happy with the service"]).shape)
print(clf.predict(embed(["not happy with the service", "really happy with the service"])))`,
    output: 'Prints the embedding shape (1, 768) — one 768-number contextual vector per sentence — and predictions for two new sentences (ideally [0, 1]: negative, then positive). With four training examples the result is illustrative only; fine-tuning on thousands of examples is what delivers the large accuracy gains.',
    pitfalls: [
      'Skipping the TF-IDF baseline and never learning whether the transformer was worth its cost.',
      'Silently truncating long documents at 512 tokens and losing the important part.',
      'Fine-tuning with a large learning rate or too many epochs on a small dataset, destroying the pretrained knowledge.',
      'Underestimating inference cost and latency in production.',
    ],
    related: ['sentence-embeddings', 'word-embeddings', 'tf-idf', 'self-supervised-learning', 'dec-text-representation', 'onnx'],
    next: ['dec-text-representation', 's4'],
    nextText: 'Revisit the representation decision with cost in mind, then continue to feature engineering and selection.',
  },
};
