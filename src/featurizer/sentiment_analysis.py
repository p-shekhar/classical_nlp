import ast
from typing import Any, Dict, Iterable, Tuple, Union

from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer

import yaml


class Featurizer:
    def __init__(self) -> None:
        pass

    def bow_features(self,
                     *args,
                     ngram_range: tuple = (1,2), # unigrams + bigrams
                     min_df: int = 5,  # ignore very rare terms
                     max_df: float = 0.8  # ignore super common terms
                     ) -> list:
        '''
        Generate Bag-of-Words features from tokenized texts.
        '''

        bow_vectorizer = CountVectorizer(
            ngram_range= ngram_range,   
            min_df= min_df,             
            max_df=max_df            
        )

        ## training the vectorizer
        X_train_docs = args[0]
        X_train_bow = bow_vectorizer.fit_transform(X_train_docs)

        features = [X_train_bow]

        ## transforming validation/tests or both
        if len(args) == 2:
            X_val_docs = args[1]
            X_val_bow = bow_vectorizer.transform(X_val_docs)
            features.append(X_val_bow)

        elif len(args) == 3:
            X_val_docs = args[1]
            X_test_docs = args[2]
            X_val_bow = bow_vectorizer.transform(X_val_docs)
            X_test_bow = bow_vectorizer.transform(X_test_docs)
            features.append(X_val_bow)
            features.append(X_test_bow)
        
        return bow_vectorizer, features
    


    def hashing(self,
                *args,
                n_features: int =2**20,      # 1,048,576 features
                alternate_sign: bool =False,  # keep all TFs positive (easier for some models)
                ngram_range: tuple =(1, 2),    # still use uni+bi-grams
                norm: str ="l2"
        ) -> list:

        hash_vectorizer = HashingVectorizer(
                n_features=n_features,      # 1,048,576 features
                alternate_sign=alternate_sign,  # keep all TFs positive (easier for some models)
                ngram_range=ngram_range,    # still use uni+bi-grams
                norm=norm
            )

        ## transform train, val and test dataset
        features = []
        for docs in args:
            X_tfidf_hash = hash_vectorizer.transform(docs)
            features.append(X_tfidf_hash)

        return hash_vectorizer, features
    


    
    def tfidf_character(self,
                        *args, 
                        ngram_range: tuple = (3,5), # character 3-grams to 5-grams
                        min_df: int =5,
                        max_df: float =0.8,
                        sublinear_tf: bool=True               
                    ) -> list:
        """
        Given train, val, test documents (list of strings), fit a TfidfVectorizer on train set,
        and transform all three sets to get TF-IDF weighted feature matrices.
        Returns the fitted vectorizer and the three TF-IDF feature matrices.
        """ 

        tfidf_char_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,   
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,
        )

        # Fit on training data  
        X_train_docs = args[0]
        X_train_tfidf_char = tfidf_char_vectorizer.fit_transform(X_train_docs)
        features = [X_train_tfidf_char]

        # Transform validation and test data    
        if len(args)==2:
            X_val_docs = args[1]
            X_val_tfidf_char = tfidf_char_vectorizer.transform(X_val_docs)
            features.append(X_val_tfidf_char)


        elif len(args)==3:
            X_val_docs = args[1]
            X_test_docs = args[2]
            X_val_tfidf_char = tfidf_char_vectorizer.transform(X_val_docs)
            X_test_tfidf_char = tfidf_char_vectorizer.transform(X_test_docs)
            features.append(X_val_tfidf_char)
            features.append(X_test_tfidf_char)
        
        return tfidf_char_vectorizer, features
    

    def tfidf_word(self,
                   *args, 
                    ngram_range: tuple = (1,2), 
                    min_df: int =5, 
                    max_df: float =0.8, 
                    sublinear_tf: bool =True):
        """
        Given train, val, test documents (list of strings), fit a TfidfVectorizer on train set,
        and transform all three sets to get TF-IDF weighted feature matrices.
        Returns the fitted vectorizer and the three TF-IDF feature matrices.
        """

        # Initialize TfidfVectorizer
        tfidf_vectorizer = TfidfVectorizer(
                ngram_range=ngram_range,      # unigrams + bigrams
                min_df=min_df,                # ignore very rare terms (appearing in < 5 docs)
                max_df=max_df,              # ignore extremely common terms (in > 80% of docs)
                sublinear_tf=sublinear_tf,       # use 1 + log(tf)
        )

        # Fit on training data
        X_train_docs = args[0]
        X_train_tfidf = tfidf_vectorizer.fit_transform(X_train_docs)
        features = [X_train_tfidf]

        # Transform validation and test data
        if len(args)==2:
            X_val_docs = args[1]
            X_val_tfidf = tfidf_vectorizer.transform(X_val_docs)
            features.append(X_val_tfidf)

        elif len(args)==3:
            X_val_docs = args[1]
            X_test_docs = args[2]
            X_val_tfidf = tfidf_vectorizer.transform(X_val_docs)
            X_test_tfidf = tfidf_vectorizer.transform(X_test_docs)
            features.append(X_val_tfidf)
            features.append(X_test_tfidf)
            
        return tfidf_vectorizer, features


    def run(
        self,
        config: Union[str, Dict[str, Any]],
        *datasets: Iterable[str],
    ) -> Tuple[Any, list]:
        """
        Dispatch to the selected featurizer based on config.

        Expected config shape (flexible):
        - featurizer:
            name: tfidf_word
            params: {min_df: 5, max_df: 0.8}
        or:
        - featurizer_name: tfidf_word
          featurizer_params: {...}
        """
        if isinstance(config, str):
            with open(config, "r", encoding="utf-8") as handle:
                config_data = yaml.safe_load(handle) or {}
        else:
            config_data = config or {}

        if "featurizer" in config_data:
            featurizer_cfg = config_data.get("featurizer", {}) or {}
            featurizer_name = featurizer_cfg.get("name")
            featurizer_params = featurizer_cfg.get("params", {}) or {}
            featurizer_configs = featurizer_cfg.get("configs", {}) or {}
            if featurizer_name in featurizer_configs:
                featurizer_params = featurizer_configs.get(featurizer_name, {}) or {}
        else:
            featurizer_name = config_data.get("featurizer_name")
            featurizer_params = config_data.get("featurizer_params", {}) or {}

        if not featurizer_name:
            raise ValueError("Featurizer name not found in config.")

        if not hasattr(self, featurizer_name):
            raise ValueError(f"Unknown featurizer: {featurizer_name}")

        ngram_value = featurizer_params.get("ngram_range")
        if isinstance(ngram_value, list):
            featurizer_params["ngram_range"] = tuple(ngram_value)
        elif isinstance(ngram_value, str):
            try:
                parsed = ast.literal_eval(ngram_value)
                if isinstance(parsed, (list, tuple)):
                    featurizer_params["ngram_range"] = tuple(parsed)
            except (ValueError, SyntaxError):
                pass

        featurizer_fn = getattr(self, featurizer_name)
        return featurizer_fn(*datasets, **featurizer_params)

    
