from datasets import Dataset, load_from_disk, DatasetDict, disable_progress_bar
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
import unicodedata
import re
import string
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import spacy

class Preprocessing_imdb:
    def __init__(self, 
                 dataset, 
                 val_size, 
                 random_state,
                 ):
        self.dataset = dataset
        self.val_size = val_size
        self.random_state = random_state
        self.processed_data = None




    def data_hygiene_imdb(self) -> DatasetDict:
        '''        
        Carries out initial data hygiene preprocessing
        # - Remove duplicates / near-duplicates
        # - Train–validation–test split
        # - Stratified by label
        # - Fix label encoding
        # - Stable mapping across splits
        '''
        
        # Convert to pandas DataFrame for easier manipulation
        df_train = self.dataset["train"].to_pandas().reset_index(drop=True)
        df_test  = self.dataset["test"].to_pandas().reset_index(drop=True)
        # print('---- Shapes before cleaning ----')
        # print(f'Training: {df_train['label'].value_counts()}')
        # print(f'Testing: {df_test['label'].value_counts()}')

        ## Defining label mappings
        label2id = {0: 0, 1: 1}
        id2label = {0: "neg", 1: "pos"}


        ## Removing duplicates
        before_train = len(df_train)
        before_test = len(df_test)

        df_train = df_train.drop_duplicates(subset=["text"]).reset_index(drop=True)
        df_test  = df_test.drop_duplicates(subset=["text"]).reset_index(drop=True)

        after_train = len(df_train)
        after_test = len(df_test)
        
        # print('---- Removing duplicates ----')
        # print("Train: ", before_train, "→", after_train, " (removed:", before_train - after_train, ")")
        # print("Test : ", before_test,  "→", after_test,  " (removed:", before_test  - after_test,  ")")

        ## Splitting into train and validation sets
        X = df_train["text"].to_list()
        y = df_train["label"].to_numpy()

        X_train, X_val, y_train, y_val = train_test_split(X,
                                                            y,
                                                            test_size=self.val_size,
                                                            random_state=self.random_state,
                                                            stratify=y  # this makes it stratified by label
                                                        )

        # print('---- Train/Val split ----')
        # print("Train size:", len(X_train))
        # print('Train label distribution:\n', pd.Series(y_train).value_counts())
        # print("Validation size:", len(X_val))
        # print('Validation label distribution:\n', pd.Series(y_val).value_counts())

        ## Creating final DataFrames
        df_train_final = pd.DataFrame({"text": X_train, "label": y_train})
        df_val_final   = pd.DataFrame({"text": X_val,   "label": y_val}) 
        df_test  = df_test  # already defined       

        self.processed_data = DatasetDict({
        "train": Dataset.from_pandas(df_train_final.reset_index(drop=True)),
        "validation": Dataset.from_pandas(df_val_final.reset_index(drop=True)),
        "test": Dataset.from_pandas(df_test.reset_index(drop=True)),
        })

        return self.processed_data



    def normalize_text(self,
                       text: str,
                       *,
                       lowercase: bool = True,
                       strip_accents: bool = True,
                       form: str = "NFKD"
                    ) -> str:
        """
        Character-level text normalization.
            
        Steps:
        1. Unicode normalization (NFKD by default)
        2. Strip accents / diacritics (if strip_accents=True)
        3. Lowercase (if lowercase=True)
        """
        if text is None:
            return ""

        # Make sure it's a string
        s = str(text)

        # 1) Unicode normalization
        s = unicodedata.normalize(form, s)

        # 2) Strip combining characters (accents/diacritics)
        if strip_accents:
            s = "".join(ch for ch in s if not unicodedata.combining(ch))

        # 3) Lowercase if requested
        if lowercase:
            s = s.lower()

        return s
    

    def clean_noise(self,
                    text: str,
                    *,
                    remove_html: bool = True,
                    remove_urls: bool = True,
                    normalize_whitespace: bool = True
                ) -> str:
        """
        Remove common noise from raw text BEFORE tokenization.

        Steps:
        1. Remove HTML tags
        2. Remove URLs
        3. Normalize whitespace
        """
        if text is None:
            return ""

        s = str(text)

        # 1) Remove HTML / XML tags
        if remove_html:
            s = re.sub(r"<[^>]+>", " ", s)

        # 2) Remove URLs
        if remove_urls:
            s = re.sub(r"http[s]?://\S+|www\.\S+", " ", s)

        # 3) Normalize whitespace
        if normalize_whitespace:
            s = re.sub(r"\s+", " ", s)

        return s
    
    
    def tokenize(self,
                 text: str,
                 TOKEN_PATTERN:str =  r"\w+|[^\w\s]"
                ):
        """
        Tokenize text into a list of tokens (words + punctuation).

        Examples:
        "this movie was great!" -> ["this", "movie", "was", "great", "!"]
        """
        if text is None:
            return []
        s = str(text)
        return re.findall(TOKEN_PATTERN, s)
    


    
    def clean_tokens(self, 
                     tokens: list,
                     keep_punct: set = {"!", "?"},
                     min_len=2,
                     normalize_numbers=True):
        """
        Clean a list of tokens.

        Steps:
        - Keep alphabetic words
        - Keep '!' and '?' (configurable)
        - Normalize pure numbers to <NUM> (optional)
        - Drop other punctuation
        - Drop very short tokens (min_len), with exceptions
        """
        cleaned = []

        for tok in tokens:
            if tok is None:
                continue
            t = str(tok)

            # 1) Handle numbers
            if t.isdigit():
                if normalize_numbers:
                    cleaned.append("<NUM>")
                else:
                    cleaned.append(t)
                continue

            # 2) Keep selected punctuation (like ! and ?)
            if t in keep_punct:
                cleaned.append(t)
                continue

            # 3) Drop other pure punctuation
            if all(ch in string.punctuation for ch in t):
                continue

            # 4) Drop very short tokens (e.g., 'a', 'x')
            #    BUT keep 'i' and 'a' since they are real words.
            if len(t) < min_len and t not in {"i", "a"}:
                continue

            # 5) Everything else is kept
            cleaned.append(t)

        return cleaned
    

    def remove_stopwords(self,
                         tokens: list, 
                         stopwords: set= None,
                         negation_words: set = {"no", "not", "nor", "never"}
                        ):
        """
        Remove stopwords from a list of tokens.

        Uses a custom stopword set where negations like 'not'/'no' are KEPT.
        """
        # Base stopwords from sklearn
        base_stopwords = set(ENGLISH_STOP_WORDS)

        # Custom stopwords: all base stopwords EXCEPT negations
        if stopwords is None:
            stopwords = base_stopwords - negation_words

        return [t for t in tokens if t not in stopwords]
    

    def lemmatize_tokens(self,
                         tokens: list):
        """
        Lemmatize a list of tokens using spaCy.

        Steps:
        - Join tokens into a string
        - Run spaCy pipeline
        - Return list of lemmas
        """
        

        nlp = spacy.load("en_core_web_sm")
        if not tokens:
            return []

        text = " ".join(tokens)
        doc = nlp(text)
        return [token.lemma_ for token in doc]


    def run_pipeline(self) -> DatasetDict:
        disable_progress_bar()
        print('\n# Begin Step 1: Data Hygiene\n')
        cleaned_dataset = self.data_hygiene_imdb()

        print('\n# Begin Step 2: Text Normalization\n')
        for split in cleaned_dataset.keys():
            cleaned_dataset[split] = cleaned_dataset[split].map(
                lambda x: {"text_normalized": self.normalize_text(x["text"])}
            )

        print('\n# Begin Step 3: Noise Removal\n')
        for split in cleaned_dataset.keys():
            cleaned_dataset[split] = cleaned_dataset[split].map(
                lambda x: {"text_cleaned": self.clean_noise(x["text_normalized"])}
            )

        print('\n# Begin Step 4: Tokenization\n')
        for split in cleaned_dataset.keys():
            cleaned_dataset[split] = cleaned_dataset[split].map(
                lambda x: {"tokens": self.tokenize(x["text_cleaned"])}
            )

        print('\n# Begin Step 5: Token Normalization\n')
        for split in cleaned_dataset.keys():
            cleaned_dataset[split] = cleaned_dataset[split].map(
                lambda x: {"tokens_clean": self.clean_tokens(x["tokens"])}
            )

        print('\n# Begin Step 6: Stopword Removal\n')
        for split in cleaned_dataset.keys():
            cleaned_dataset[split] = cleaned_dataset[split].map(
                lambda x: {"tokens_nostop": self.remove_stopwords(x["tokens_clean"])}
            )

        # print('# Begin Step 7: Lemmatization...... takes hours\n')
        # for split in cleaned_dataset.keys():
        #     cleaned_dataset[split] = cleaned_dataset[split].map(
        #         lambda x: {"tokens_lemma": self.lemmatize_tokens(x["tokens_nostop"])}
        #     )

        return cleaned_dataset  
                

    



        
